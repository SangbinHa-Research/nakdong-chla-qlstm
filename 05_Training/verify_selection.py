"""Verify stored search, stopping and validation decisions. No model training or Test scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import math

ROOT = Path(__file__).resolve().parents[1]
H = (1,6,12,24)
SEEDS = tuple(range(20261012,20261017))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def search(base,h,c):
    folder=base/"optimize_v2_outputs"/f"h{h:02d}"
    status=read(folder/"status.json")
    files=sorted(folder.glob("trials/*/result.json"))
    rows=[read(f) for f in files]
    complete=[]
    best=None
    stale=0
    for seq,row in enumerate(rows):
        check(row["trial"]==seq and row["horizon"]==h and row["test"]=="SEALED","Trial identity")
        if row["status"]=="PRUNED":
            continue
        check(row["status"]=="COMPLETE","Unknown trial status")
        score=row["best_validation_macro_rmse"]
        check(math.isfinite(score) and score>=0,"Invalid score")
        complete.append(row)
        if best is None or (score<best and score<=best*(1-c["hpo_relative_improvement"])):
            best,stale=score,0
        else:
            stale+=1
        if len(complete)>=c["min_completed_trials"] and stale>=c["hpo_patience_completed"]:
            check(seq==len(rows)-1,"HPO continued beyond stopping point")
    check(len(complete)>=c["min_completed_trials"] and stale>=c["hpo_patience_completed"],"HPO stopped too early")
    check(status["completed"]==len(complete) and status["pruned"]==len(rows)-len(complete) and
          status["stale_completed"]==stale and status["failed"]==0,"HPO counts disagree")
    expected=sorted(complete,key=lambda r:(r["best_validation_macro_rmse"],r["trial"]))[:3]
    published=read(folder/"top3.json")["top3"]
    for i,(r,p) in enumerate(zip(expected,published,strict=True),1):
        check(p["rank"]==i and r["trial"]==p["trial"] and p["params"]==r["params"] and
              p["validation_macro_rmse"]==r["best_validation_macro_rmse"],"Incorrect HPO ranking")
    return expected,dict(completed=len(complete),pruned=len(rows)-len(complete),stale=stale,
                         trials=[r["trial"] for r in expected])

def check_epoch_metrics(folder, epoch, score, stations, model):
    """Check the archived Confirm record in the format saved by each trainer."""
    path = folder / f"validation_e{epoch:04d}" / "metrics.json"
    metric = read(path)
    if model == "M1":
        check(metric["test"] == "SEALED", f"Invalid split in {path}")
        values = metric["station_rmse"]
        counts = metric["counts"]
        total = metric["samples"]
    else:
        values = {name: row["rmse"] for name, row in metric["by_station"].items()}
        counts = {name: row["n"] for name, row in metric["by_station"].items()}
        total = metric["total_samples"]
    check(set(values) == set(counts) == stations, f"Station mismatch in {path}")
    check(all(n > 0 for n in counts.values()) and sum(counts.values()) == total,
          f"Validation count mismatch in {path}")
    check(all(math.isfinite(v) and v >= 0 for v in values.values()),
          f"Invalid station RMSE in {path}")
    check(abs(statistics.mean(values.values()) - metric["macro_rmse"]) <= 1e-10
          and abs(metric["macro_rmse"] - score) <= 1e-12, f"Macro-RMSE mismatch in {path}")


def stopping(folder,h,seed,rule,stations,model):
    result=read(folder/"result.json")
    history=read(folder/"history.json")
    check(result["horizon"]==h and result["seed"]==seed and result["test"]=="SEALED","Run identity")
    expected_paths = {folder / f"validation_e{i:04d}" / "metrics.json" for i in range(1, len(history)+1)}
    check(history and set(folder.glob("validation_e*/metrics.json")) == expected_paths,
          f"Missing or extra validation records in {folder}")
    best=math.inf
    anchor=math.inf
    stale=0
    for epoch,item in enumerate(history,1):
        score=item["validation_macro_rmse"]
        check(math.isfinite(score) and score>=0 and epoch==item["epoch"],"Invalid validation history")
        check_epoch_metrics(folder, epoch, score, stations, model)
        if score<best:
            best,at=score,epoch
        meaningful=score<anchor and score<=anchor*(1-rule["relative_improvement"])
        if meaningful:
            anchor,stale=score,0
        else:
            stale+=1
        check(item["patience"]==stale and item["meaningful"]==meaningful,"Patience mismatch")
        stop=epoch>=rule["min_epochs"] and stale>=rule["patience"]
        check(stop==(epoch==len(history)),"Wrong terminal epoch")
    check(result["epochs"]==len(history) and result["best_epoch"]==at and
          result["best_validation_macro_rmse"]==best,"Checkpoint selection mismatch")
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path(os.environ.get("NAKDONG_DATA", ROOT.parent/"Zenodo2")))
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    base=args.data.resolve(strict=True)
    out=args.out.resolve()
    check(not out.is_relative_to(base) and not out.is_relative_to(ROOT),"Separate output required")
    report={"horizons":{},"confirm_runs":0,"validated_epochs":0,"best_weights":0}
    weights=base/"03_Model_Weights"
    audit=read(base/"02_Kalman_Data/Common/audit_outputs/data_audit.json")
    stations=set(audit["schema"]["expected_station_order"])
    check(len(stations)==19,"Invalid station list")
    short=read(ROOT/"05_Training/DeepLSTM/M1_Optimize_v2_Config.json")
    for h in H:
        top,hpo=search(weights/"DeepLSTM",h,short)
        detail={"search":hpo}
        for arch,model,seeds in [("DeepLSTM","M1",SEEDS),("QLSTM","M2",SEEDS[:1])]:
            folder=weights/arch
            cont=folder/"confirm_outputs"
            config=read(ROOT/"05_Training"/arch/f"{model}_Confirm_Config.json")
            check(config["seeds"]==list(seeds) and config["lookback"]==24 and config["input_dim"]==6,
                  "Configuration mismatch")
            lock=read(folder/"lock_outputs/manifest.json")
            candidates=[]
            for rank in (range(1,4) if model=="M1" else [None]):
                results=[]
                for seed in seeds:
                    task=f"s{seed}_h{h:02d}_r{rank}" if model=="M1" else f"h{h:02d}_s{seed}"
                    r=stopping(cont/"runs"/task,h,seed,config["epoch_stop"],stations,model)
                    report["confirm_runs"]+=1
                    report["validated_epochs"]+=r["epochs"]
                    if rank:
                        check(r["params"]==top[rank-1]["params"] and r["hpo_trial"]==top[rank-1]["trial"],
                              "Candidate selection mismatch")
                    results.append(r)
                scores=[r["best_validation_macro_rmse"] for r in results]
                key=(statistics.mean(scores),statistics.stdev(scores) if rank else 0,
                     results[0].get("parameter_count",0),sum(r["train_work_seconds"] for r in results),rank)
                candidates.append((key,results))
            key,selected=min(candidates,key=lambda p:p[0])
            if model=="M1":
                record=read(cont/f"selection_h{h:02d}.json")
                check(record["selected_rank"]==key[-1] and record["selected_params"]==selected[0]["params"]
                      and math.isclose(record["selected_mean_macro_rmse"],key[0],abs_tol=1e-12),"Wrong winning rank")
            for r in selected:
                row,=[k for k in lock["runs"] if k["horizon"]==h and k["seed"]==r["seed"]]
                chk=folder/"finaltrain_outputs"/f"h{h:02d}_s{r['seed']}"/"best.checkpoint"
                got=hashlib.sha256(chk.read_bytes()).hexdigest()
                training_hash=r["best_checkpoint_sha256"] if model=="M1" else r["checkpoint_sha256"]["best"]
                check(row["best_epoch"]==r["best_epoch"] and row["validation_macro_rmse"]==r["best_validation_macro_rmse"]
                      and got==row["checkpoint_sha256"]["best"]==training_hash,"Model lock mismatch")
                report["best_weights"]+=1
            detail[model]={"rank":key[-1],"best_epochs":[r["best_epoch"] for r in selected],
                           "validation_macro_rmse":[r["best_validation_macro_rmse"] for r in selected]}
        report["horizons"][h]=detail
        print(h,hpo,"rank",detail["M1"]["rank"])
    out.mkdir(parents=True,exist_ok=False)
    with (out/"selection.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print("Confirmed",report["confirm_runs"],"runs and",report["best_weights"],"locks")

if __name__=="__main__":
    main()

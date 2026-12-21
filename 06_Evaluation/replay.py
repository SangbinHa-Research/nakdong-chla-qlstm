"""Replay locked M1/M2 checkpoints against saved, paired predictions. No training."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.dont_write_bytecode = True
import numpy as np
from station_inputs import ROOT, FIRST, STEP, HORIZONS, N, TEST, TRAIN, check, read, sha, windows

ENGINE = ROOT/"03_Models/QLSTM/FastQLSTM_Engine"
M1 = ROOT/"03_Models/DeepLSTM"
MODELS = {"M2":("QLSTM","05_QLSTM_Predictions"),"M1":("DeepLSTM","04_DeepLSTM_Predictions")}
ATOL = 1e-5
RTOL = 1e-5
FIELDS = "Model Station Origin_Time Target_Time Horizon Seed Split Sample_ID y_true y_pred Checkpoint_SHA256".split()

def engine_id():
    release = read(ENGINE/"RELEASE_MANIFEST.json")
    for name, entry in release["distribution_files"].items():
        f = (ENGINE/name).resolve(strict=True)
        check(f.is_relative_to(ENGINE) and sha(f)==entry["sha256"], "Engine mismatch "+name)
    return release["final_tree_sha256"]

def restore(torch, model, weight_dir, row):
    seed,h = row["seed"],row["horizon"]
    source = weight_dir/"finaltrain_outputs"/f"h{h:02d}_s{seed}"
    meta = read(source/"manifest.json")
    expected = row["checkpoint_sha256"]["best"]
    check(meta["checkpoint_sha256"]["best"]==expected and meta["model"]==model and
          meta["seed"]==seed and meta["horizon"]==h and meta["training_only_weights"] is True and
          not meta["train_plus_validation_refit"], "Model identity or training policy mismatch")
    cp = (source/"best.checkpoint").read_bytes()
    check(hashlib.sha256(cp).hexdigest()==expected and cp[:8]==b"NKDLCP01" and
          hashlib.sha256(cp[72:]).hexdigest().encode()==cp[8:72], "Checkpoint integrity failure")
    data = torch.load(io.BytesIO(cp[72:]), map_location="cpu", weights_only=True)
    state = data["state"]
    check(data["kind"]=="best" and data["manifest_sha256"]==row["source_run_manifest_sha256"] and
          state["best_epoch"]==row["best_epoch"]==meta["best_epoch"] and
          state["validation_macro_rmse"]==row["validation_macro_rmse"], "Wrong validation checkpoint")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if model == "M1":
        from M1_DeepLSTM import DeepLSTM
        p = meta["selected_params"]
        net = DeepLSTM(input_dim=6, hidden_dim=p["hidden_dim"], num_layers=p["num_layers"],dropout=p["dropout"])
    else:
        from qlstm_engine import QLSTMEngine
        p = read(ROOT/"05_Training/QLSTM/M2_Confirm_Config.json")
        check([p[k] for k in ("input_dim","hidden_dim","n_qubits","circuit_depth","entanglement_offsets",
                               "batch_size","dtype")]==[6,4,4,1,[1],512,"float32"],"QLSTM configuration changed")
        net = QLSTMEngine(input_dim=6,hidden_dim=4,n_qubits=4,circuit_depth=1,output_dim=1,
                          entanglement_offsets=(1,),quantum_seed_base=seed)
    check(all(v.dtype==torch.float32 for v in state["model"].values()),"Unexpected model dtype")
    net.load_state_dict(state["model"],strict=True)
    return net.to("cuda:0").eval(), int(p["batch_size"])

def verify_run(torch,net,batch,model,row,arrays,stations,prep,archive,counts,full,times):
    h,seed = row["horizon"],row["seed"]
    key = f"h{h:02d}_s{seed}"
    scaler = prep["scalers"]["target_by_horizon"][str(h)]
    stats = dict(model=model,horizon=h,seed=seed,epoch=row["best_epoch"],batch=batch,
                 checkpoint_sha256=row["checkpoint_sha256"]["best"],rows=0,exact=0,outside_tolerance=0,
                 max_abs_error=0.,stations=0,splits={"Training":0,"Validation":0,"Test":0})
    for sid,(kal,raw) in enumerate(arrays):
        name = stations[sid]
        folder = archive/"predictions"/key/f"station_{sid:02d}"
        ids = windows(kal,raw,h)
        n = len(ids)
        check(len(list(folder.glob("*.csv.gz")))==(n+8191)//8192,"Mismatched chunk count")
        expected = counts[key][name]
        n_test = int(np.count_nonzero(ids+h>=TEST))
        check(expected["Test"]==n_test and n==sum(expected.values()),"Sample count mismatch")
        first = 0 if full else n-n_test
        for start in range((first//8192)*8192,n,8192):
            f = folder/f"chunk_{start//8192:06d}.csv.gz"
            with gzip.open(f,"rt",encoding="utf-8-sig",newline="") as source:
                reader=csv.reader(source)
                check(next(reader)==FIELDS,"Prediction header mismatch")
                rows=list(reader)
            chunk = ids[start:start+8192]
            check(len(rows)==len(chunk),"Unexpected chunk length")
            begin = max(0,first-start)
            for i in range((begin//batch)*batch,len(rows),batch):
                orig = chunk[i:i+batch]
                x = np.ascontiguousarray(kal[orig[:,None]+np.arange(-23,1)],dtype=np.float32)
                y = net(torch.from_numpy(x).to("cuda:0")).cpu().numpy().reshape(-1)
                y = y.astype(np.float64)*scaler["scale"]+scaler["mean"]
                skip=max(0,begin-i)
                y=y[skip:]
                original=rows[i+skip:i+batch]
                check(len(y)==len(original) and np.isfinite(y).all(),"Non-finite or missing prediction")
                for t,r in zip(orig[skip:].tolist(),original,strict=True):
                    split = "Training" if t+h<TRAIN else "Validation" if t+h<TEST else "Test"
                    ident = name+"|"+times[t].replace(" ","T")+f"|h{h:02d}"
                    check(r[:8]==[model,name,times[t],times[t+h],str(h),str(seed),split,ident] and
                          float(r[8])==raw[t+h] and r[10]==stats["checkpoint_sha256"],"Archive pairing mismatch "+ident)
                    stats["splits"][split]+=1
                ref=np.array([float(r[9]) for r in original])
                check(np.isfinite(ref).all(),"Non-finite archived prediction")
                residual=np.abs(y-ref)
                stats["rows"]+=len(ref)
                stats["exact"]+=int(np.count_nonzero(residual==0))
                stats["max_abs_error"]=max(stats["max_abs_error"],float(residual.max()))
                stats["outside_tolerance"]+=int(np.count_nonzero(residual > ATOL+RTOL*np.abs(ref)))
        stats["stations"]+=1
    return stats

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(os.environ.get("NAKDONG_DATA", ROOT.parent/"Zenodo2")))
    parser.add_argument("--inputs",type=Path,required=True,help="Output of station_inputs.py")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",choices=["M1","M2","both"],default="both")
    parser.add_argument("--full",action="store_true",help="Include Training and Validation; default is Test only.")
    args=parser.parse_args()
    data,args.inputs=args.data.resolve(strict=True),args.inputs.resolve(strict=True)
    out=args.out.resolve()
    check(not any(out.is_relative_to(p) for p in (data,args.inputs,ROOT)),"Separate destination required")
    out.mkdir(parents=True,exist_ok=False)
    for k in ("TMP","TEMP","TMPDIR","XDG_CACHE_HOME","MPLCONFIGDIR","CUDA_CACHE_PATH","TORCH_HOME","NUMBA_CACHE_DIR"):
        os.environ[k]=str(out)
    import torch
    check(torch.cuda.is_available(),"CUDA is required for the published path")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    sys.path[:0]=[str(M1),str(ENGINE)]
    prep=read(data/"02_Kalman_Data/Common/preprocessing_outputs/preprocessing_manifest.json")
    info=read(args.inputs/"verified.json")
    check(info["sources"]==prep["source_sha256"] and len(info["stations"])==19,"Unexpected input source")
    arrays=[]
    for sid in range(19):
        p=args.inputs/f"station_{sid:02d}.npz"
        check(sha(p)==info["cache"][p.name],"Damaged station cache")
        with np.load(p,allow_pickle=False) as src:
            arrays.append((src["kalman"],src["raw"]))
    report=dict(atol=ATOL,rtol=RTOL,device=torch.cuda.get_device_name(0),torch=torch.__version__,
                python=sys.version.split()[0],cuda=torch.version.cuda,numpy=np.__version__,
                scope="all periods" if args.full else "independent Test",runs=[])
    times=[(FIRST+i*STEP).isoformat(" ") for i in range(N)]
    for model,(name,folder) in MODELS.items():
        if args.model not in ("both",model):
            continue
        weights=data/"03_Model_Weights"/name
        lock=read(weights/"lock_outputs/manifest.json")
        if model=="M2":
            check(lock["final_engine_sha256"]==engine_id(),"Engine identity mismatch")
        expected={(h,s) for h in HORIZONS for s in (range(20261012,20261017) if model=="M1" else [20261012])}
        check(lock["model"]==model and lock["status"]=="READY_FOR_TEST" and len(lock["runs"])==len(expected)
              and {(r["horizon"],r["seed"]) for r in lock["runs"]}==expected,"Run matrix changed")
        archive=data/folder
        counts=read(archive/"completion.json")["counts"]
        for row in lock["runs"]:
            t=time.monotonic()
            net,batch=restore(torch,model,weights,row)
            with torch.inference_mode():
                result=verify_run(torch,net,batch,model,row,arrays,info["stations"],prep,archive,counts,args.full,times)
            result["elapsed_seconds"]=round(time.monotonic()-t,3)
            report["runs"].append(result)
            with (out/f"{model}_h{row['horizon']:02d}_s{row['seed']}.json").open("x") as f:
                json.dump(result,f,indent=2)
            print(model,row["horizon"],row["seed"],result["rows"],result["max_abs_error"],
                  result["outside_tolerance"],result["elapsed_seconds"],flush=True)
            del net
    report["passed"]=all(x["outside_tolerance"]==0 for x in report["runs"])
    with (out/"replay.json").open("x") as f:
        json.dump(report,f,indent=2)
    check(report["passed"],"One or more predictions outside pre-set tolerance")

if __name__=="__main__":
    main()

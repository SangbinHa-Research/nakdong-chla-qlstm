"""Build a private, fresh Training/Validation workspace. Never train during preparation."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"06_Evaluation"))
from station_inputs import FIRST, STEP, HORIZONS, TRAIN, TEST, check, read, sha, windows

def store(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)

def copy(source,dest):
    import shutil
    dest.parent.mkdir(parents=True,exist_ok=True)
    with source.open("rb") as f,dest.open("xb") as out:
        shutil.copyfileobj(f,out)
    check(sha(source)==sha(dest),"Copy verification failed")

def populate(out,extra,data):
    dl=out/"06_DL"
    common=dl/"00_Common"
    for folder,dest in [("04_Common",common),("03_Models/QLSTM/FastQLSTM_Engine",dl/"03_Models/QLSTM/FastQLSTM_Engine"),
                        ("05_Training/DeepLSTM",dl/"M1"),("05_Training/QLSTM",dl/"M2")]:
        source=ROOT/folder
        for p in source.rglob("*"):
            if p.is_file() and p.suffix in (".md",".py",".json",".sh",".ps1",".txt"):
                copy(p,dest/p.relative_to(source))
    copy(ROOT/"03_Models/DeepLSTM/M1_DeepLSTM.py",dl/"M1/M1_DeepLSTM.py")
    for relative in ["01_Raw_Data/Nakdong_Raw.xlsx","02_Kalman_Data/Nakdong_Kalman.xlsx"]:
        copy(extra/relative,out/"01_Kalman/Nakdong"/Path(relative).name)
    for task in ("audit_outputs","common_index_outputs","preprocessing_outputs"):
        for p in (data/"02_Kalman_Data/Common"/task).iterdir():
            if p.is_file() and p.suffix in (".json",".gz",".csv"):
                copy(p,common/task/p.name)
    return dl,common

def prepare(data,inputs,extra,out):
    check(not any(out.is_relative_to(p) for p in (ROOT,data,extra,inputs)),"Choose a fresh destination")
    out.mkdir(parents=True,exist_ok=False)
    dl,common=populate(out,extra,data)
    policy_file=common/"Nakdong_DL_ExecutionConfig.json"
    policy=read(policy_file)
    check(policy["test"]=="SEALED" and policy["final_training_enabled"] is False and
          policy["lookback"]==24 and tuple(policy["horizons"])==tuple(HORIZONS),
          "Unexpected study settings")
    for name,expected in policy["model_config_sha256"].items():
        config=dl/name[:2]/name
        check(config.resolve().is_relative_to(dl) and sha(config)==expected,"Model configuration changed "+name)
    verified=read(inputs/"verified.json")
    scaler=common/"preprocessing_outputs/preprocessing_manifest.json"
    index=common/"common_index_outputs/common_index_manifest.json"
    pre=read(scaler)
    idx=read(index)
    names=verified["stations"]
    check(names==read(common/"audit_outputs/data_audit.json")["schema"]["expected_station_order"],
          "Station order mismatch")
    check(verified["sources"]==pre["source_sha256"],"Wrong source workbooks")
    for k in ("Raw","Kalman"):
        check(sha(out/f"01_Kalman/Nakdong/Nakdong_{k}.xlsx")==verified["sources"][k],"Input hash mismatch")
    proof=dict(source_sha256=verified["sources"],historical_scaler_sha256=sha(scaler),
               index_manifest_sha256=sha(index),protocol_sha256=sha(policy_file))
    cache=common/"prestage7_d_outputs/data"
    cache.mkdir(parents=True)
    files={}
    splits=("Training","Validation")
    groups={(h,s):[] for h in HORIZONS for s in splits}
    metadata={str(h):{s:[] for s in splits} for h in HORIZONS}
    counts={str(h):{s:0 for s in splits} for h in HORIZONS}
    for sid,name in enumerate(names):
        p=inputs/f"station_{sid:02d}.npz"
        check(sha(p)==verified["cache"][p.name],"Input cache changed")
        with np.load(p,allow_pickle=False) as z:
            x,y=z["kalman"].copy(),z["raw"].copy()
        # Truncate the new training cache before any sample is selected.
        x[TEST:]=np.nan
        y[TEST:]=np.nan
        with (cache/p.name).open("xb") as f:
            np.savez(f,kalman=x[:TEST],raw=y[:TEST])
        files[p.name]=sha(cache/p.name)
        for h in HORIZONS:
            origins=windows(x,y,h)
            for split in splits:
                full=origins[(origins+h<TRAIN)==(split=="Training")]
                check(len(full)==idx["counts"][str(h)]["by_station"][name][split] and
                      len(full)>=27 and (full+h<TEST).all(),"Invalid training population")
                counts[str(h)][split]+=len(full)
                t=full[:27]
                fitted=pre["scalers"]["target_by_horizon"][str(h)]
                xx=x[t[:,None]+np.arange(-23,1)]
                yy=((y[t+h]-fitted["mean"])/fitted["scale"]).astype("float32")[:,None]
                groups[h,split].append((xx,yy))
                for i in t.tolist():
                    metadata[str(h)][split].append(dict(Station=name,Origin_Time=str(FIRST+i*STEP),
                        Target_Time=str(FIRST+(i+h)*STEP),Forecast_Horizon=h,Split=split,Raw_Target_Original=float(y[i+h])))
    for h in HORIZONS:
        check(sha(common/f"common_index_outputs/common_index_h{h:02d}_train_validation.csv.gz")==idx["output_files"][str(h)]["sha256"],
              "Damaged paired index")
    store(cache/"manifest.json",dict(status="PASS",proof=proof,files=files,n_hours=TEST,stations=names,
                                     scope="Verified Training and Validation rows only"))
    registry=common/"distribution_inputs.json"
    store(registry,dict(format="nakdong-working-copy-v2",test="SEALED",counts=counts,
                         files={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()}))
    arrays={f"h{h}_{s}_{label}":np.concatenate([pair[j] for pair in groups[h,s]])
            for h,s in groups for j,label in enumerate(("x","y"))}
    check(all(np.isfinite(v).all() for v in arrays.values()),"Non-finite diagnostic samples")
    for model in ("M1","M2"):
        alignment=dict(alignment_sha256=sha(registry),current_design_sha256=proof["protocol_sha256"],
                       confirmation_sha256=sha(dl/model/f"{model}_Confirm_Config.json"),mode="distribution")
        pilot=dl/model/"pilot_outputs"
        samples=pilot/"samples/local"
        samples.mkdir(parents=True)
        with (samples/"windows.npz").open("xb") as f:
            np.savez_compressed(f,**arrays)
        order=pre["feature_order"]["kalman_6"]
        store(samples/"manifest.json",dict(status="PASS",model=model,test="SEALED",scope="Input preparation only",
            sample_count_per_split_horizon=513,sample_selection="First 27 eligible origins per station and split",
            stations=names,input_features=order,input_dim=6,metadata=metadata,proof=proof,alignment=alignment,
            target_scalers=pre["scalers"]["target_by_horizon"],
            feature_order_sha256=hashlib.sha256(json.dumps(order,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
            index_sha256={str(h):idx["output_files"][str(h)]["sha256"] for h in HORIZONS},
            source_code_sha256=sha(dl/model/(model+"_Pilot_Data.py")),windows_sha256=sha(samples/"windows.npz")))
        store(pilot/"prepared.json",dict(relative_directory="samples/local",sha256=sha(samples/"manifest.json")))
    print("Prepared input windows only. No pilot result, training run, model lock or Test authorisation was created.")

def inspect_workspace(work):
    from importlib import import_module
    dl=work/"06_DL"
    for model,adapter in [("M1","M1_Optimize_Data"),("M2","M2_Confirm_Data")]:
        sys.path.insert(0,str(dl/model))
        pilot=import_module(model+"_Pilot")
        inp=pilot.DiagnosticData()
        reader=import_module(adapter)
        d=reader.Data(require_indices=False)
        check(d.n_hours==TEST,"Test data in training cache")
        with np.load(inp.directory/"windows.npz",allow_pickle=False) as z:
            for h in HORIZONS:
                for split in ("Training","Validation"):
                    rows=inp.manifest["metadata"][str(h)][split]
                    ids=np.array([(d.stations.index(r["Station"]),
                                   int((datetime.fromisoformat(r["Origin_Time"])-FIRST)/STEP)) for r in rows],np.int32)
                    x,y=d.batch_rows(ids,h)
                    check(np.array_equal(x,z[f"h{h}_{split}_x"]) and np.array_equal(y,z[f"h{h}_{split}_y"]),
                          "Training adapter disagrees with reference")
        print(model,"validated 4,104 paired windows; no optimizer or fit invoked")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path(os.environ.get("NAKDONG_DATA", ROOT.parent/"Zenodo2")))
    ap.add_argument("--supplement",type=Path)
    ap.add_argument("--inputs",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--check-only",action="store_true")
    a=ap.parse_args()
    if a.check_only:
        inspect_workspace(a.out.resolve(strict=True))
    elif not a.inputs:
        ap.error("--inputs from station_inputs.py is required")
    else:
        prepare(a.data.resolve(strict=True),a.inputs.resolve(strict=True),
                (a.supplement or a.data).resolve(strict=True),a.out.resolve())

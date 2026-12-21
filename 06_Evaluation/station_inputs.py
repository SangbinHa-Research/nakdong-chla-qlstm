"""Rebuild and verify the six-channel hourly inputs from authorised workbooks.

This is a read-only evaluation path. The output cache contains private input
values and is not an additional release asset.
"""
import argparse
import csv
from datetime import datetime, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIRST = datetime(2013, 11, 11, 12)
STEP = timedelta(hours=1)
N = 106344
TRAIN = 71340
TEST = 88860
HORIZONS = (1, 6, 12, 24)

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check(test, msg):
    if not test:
        raise ValueError(msg)

def windows(kal, raw, h):
    orig = np.arange(23, N-h)
    count = np.r_[0, np.isfinite(kal).all(axis=1).cumsum()]
    return orig[(count[orig+1] - count[orig-23] == 24) & np.isfinite(raw[orig+h])]

def station(ws, header, features):
    rows = ws.iter_rows(values_only=True)
    check(list(next(rows)) == header and ws.max_row == N+1, "Workbook schema or length changed")
    result = np.empty((N,6) if features else N, dtype=np.float64)
    count = 0
    for i,r in enumerate(rows):
        check(r[0] == FIRST+i*STEP, f"{ws.title} hour mismatch {i}")
        result[i] = r[1:7] if features else r[6]
        count += 1
    check(count == N, "Incomplete sheet")
    return result

def verify_indices(base, stations, sets):
    times = [(FIRST+i*STEP).isoformat(" ") for i in range(N)]
    report = {}
    for h in HORIZONS:
        source = base/f"common_index_outputs/common_index_h{h:02}_train_validation.csv.gz"
        cnt = dict(Training=0,Validation=0,Test=0)
        with gzip.open(source, "rt", encoding="utf-8-sig",newline="") as stream:
            reader = csv.reader(stream)
            check(next(reader)==["Station","Origin_Time","Input_Start","Input_End","Target_Time",
                                "Forecast_Horizon","Split","Kalman_24h_Complete","Raw_Target_Available"],"Index schema")
            for name,origins in zip(stations,sets[h],strict=True):
                for t in origins.tolist():
                    split = "Training" if t+h < TRAIN else "Validation" if t+h < TEST else "Test"
                    cnt[split] += 1
                    if split != "Test":
                        check(next(reader)==[name,times[t],times[t-23],times[t],times[t+h],str(h),split,"True","True"],
                              f"Index mismatch {name} h={h} t={t}")
            check(next(reader,None) is None,"Extra index rows")
        report[h] = cnt
    return report

def main():
    from openpyxl import load_workbook
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("NAKDONG_DATA", ROOT.parent/"Zenodo2")))
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extra = (args.supplement or args.data).resolve(strict=True)
    data = args.data.resolve(strict=True)
    out = args.out.resolve()
    check(not any(out.is_relative_to(p) for p in (data,extra,ROOT)), "Choose a separate destination")
    common = data/"02_Kalman_Data/Common"
    schema = read(common/"audit_outputs/data_audit.json")["schema"]
    pre = read(common/"preprocessing_outputs/preprocessing_manifest.json")
    sources = {"Raw":extra/"01_Raw_Data/Nakdong_Raw.xlsx","Kalman":extra/"02_Kalman_Data/Nakdong_Kalman.xlsx"}
    expected = {name:sha(p) for name,p in sources.items()}
    check(expected == pre["source_sha256"], "Exact authorised input workbooks required")
    out.mkdir(parents=True, exist_ok=False)
    names = schema["expected_station_order"]
    books = {k:load_workbook(f,read_only=True,data_only=True,keep_links=False) for k,f in sources.items()}
    check(len(names)==19 and all(w.sheetnames==names for w in books.values()),"Sheet order changed")
    order = pre["feature_order"]["kalman_6"]
    check(order==schema["workbooks"]["Kalman"]["headers"][1:],"Wrong feature order")
    ks = [pre["scalers"]["kalman"][k] for k in order]
    means = np.array([x["mean"] for x in ks])
    scales = np.array([x["scale"] for x in ks])
    inputs,targets,sets = [],{h:[] for h in HORIZONS},{h:[] for h in HORIZONS}
    summary = dict(sources=expected, stations=names, cache={}, scalers={})
    try:
        for sid,name in enumerate(names):
            raw = station(books["Raw"][name],schema["workbooks"]["Raw"]["headers"],False)
            kal = station(books["Kalman"][name],schema["workbooks"]["Kalman"]["headers"],True)
            union = np.zeros(N+1,dtype=np.int64)
            for h in HORIZONS:
                origins = windows(kal,raw,h)
                sets[h].append(origins)
                t = origins[origins+h < TRAIN]
                targets[h].append(raw[t+h])
                union[t-23] += 1
                union[t+1] -= 1
            inputs.append(kal[union.cumsum()[:-1]>0])
            path = out/f"station_{sid:02d}.npz"
            with path.open("xb") as stream:
                np.savez(stream,kalman=((kal-means)/scales).astype(np.float32),raw=raw)
            summary["cache"][path.name] = sha(path)
            print(f"Verified time axis {sid+1}/19 {name}",flush=True)
    finally:
        for b in books.values():
            b.close()
    def compare(key,x,fit):
        mean_delta = abs(float(x.mean())-fit["mean"])
        sd_delta = abs(float(x.std(ddof=0))-fit["population_std"])
        check(x.size==fit["count"] and max(mean_delta,sd_delta)<1e-9,"Training scaler mismatch "+key)
        summary["scalers"][key] = {"n":int(x.size),"mean_abs_diff":mean_delta,"std_abs_diff":sd_delta}
    x = np.concatenate(inputs)
    for i,fit in enumerate(ks):
        compare(order[i],x[:,i],fit)
    for h in HORIZONS:
        compare(f"target_{h}",np.concatenate(targets[h]),pre["scalers"]["target_by_horizon"][str(h)])
    summary["splits"] = verify_indices(common,names,sets)
    with (out/"verified.json").open("x", encoding="utf-8") as f:
        json.dump(summary,f,indent=2,ensure_ascii=False)
    print("Verified indexes and Training-only statistics",summary["splits"])

if __name__ == "__main__":
    main()

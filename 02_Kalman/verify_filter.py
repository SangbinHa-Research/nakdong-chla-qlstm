"""Check causal filtering from saved Training parameters. No fitting or network I/O."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import numpy as np
from Nakdong_Kalman import load_dependencies, filter_and_impute, has_critical_issues

ROOT = Path(__file__).resolve().parents[1]

def samples(ws):
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    times = []
    values = np.empty((106344,6),np.float64)
    for i,row in enumerate(rows):
        times.append(row[0])
        values[i] = row[1:7]
    if len(times)!=len(values) or any(b-a!=timedelta(hours=1) for a,b in zip(times,times[1:])):
        raise ValueError("Invalid time grid in "+ws.title)
    return header, times, values

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path(os.environ.get("NAKDONG_DATA", ROOT.parent/"Zenodo2")))
    ap.add_argument("--supplement",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    extra=(args.supplement or args.data).resolve(strict=True)
    out=args.out.resolve()
    if any(out.is_relative_to(p) for p in (ROOT,args.data.resolve(),extra)):
        ap.error("Use a separate output path")
    out.mkdir(parents=True,exist_ok=False)
    deps=load_dependencies()
    def book(p):
        return deps.load_workbook(p,read_only=True,data_only=True,keep_links=False)
    cfg=book(args.data/"02_Kalman_Data/Nakdong_Parameters.xlsx")
    header,*records=cfg["Parameters"].values
    params={(r[0],r[1]):dict(zip(header,r)) for r in records}
    cfg.close()
    raw=book(extra/"01_Raw_Data/Nakdong_Raw.xlsx")
    ref=book(extra/"02_Kalman_Data/Nakdong_Kalman.xlsx")
    if not (raw.sheetnames==ref.sheetnames and len(raw.sheetnames)==19 and len(params)==114):
        raise ValueError("Invalid input structure")
    checks=[]
    issues=[]
    try:
        for name in raw.sheetnames:
            cols,t,original=samples(raw[name])
            cols2,t2,archive=samples(ref[name])
            if cols!=cols2 or t!=t2:
                raise ValueError("Source time/header mismatch")
            for k,variable in enumerate(cols[1:]):
                p=params[name,variable]
                fit=dict(training_mean=p["Training Mean"],training_std=p["Training Std"],
                         params=np.array([p["sigma2."+x] for x in ("irregular","level","trend")]))
                obs=original[:,k]
                generated,_=filter_and_impute(obs,t,fit,name,variable,deps,issues)
                dst=archive[:,k]
                known=np.isfinite(obs)
                filled=np.isnan(obs)&np.isfinite(dst)
                err=np.abs(generated[filled]-dst[filled])
                checks.append(dict(station=name,variable=variable,observed=int(known.sum()),
                    observed_mismatches=int(np.count_nonzero(obs[known]!=dst[known])),
                    filled=int(filled.sum()),missing=int(np.isnan(dst).sum()),
                    mask_mismatches=int(np.count_nonzero(np.isnan(generated)!=np.isnan(dst))),
                    outside_tolerance=int((~np.isclose(generated[filled],dst[filled],atol=1e-6,rtol=1e-6)).sum()),
                    max_abs_diff=float(err.max(initial=0))))
            print(name,checks[-1]["max_abs_diff"],flush=True)
    finally:
        raw.close()
        ref.close()
    passed=not has_critical_issues(issues) and not any(
        row["observed_mismatches"]+row["mask_mismatches"]+row["outside_tolerance"] for row in checks)
    with (out/"filter_check.json").open("x",encoding="utf-8") as f:
        json.dump(dict(passed=passed,atol=1e-6,rtol=1e-6,series=checks),f,ensure_ascii=False,indent=2,allow_nan=False)
    if not passed:
        sys.exit("Filter differences found. See filter_check.json")

if __name__=="__main__":
    main()

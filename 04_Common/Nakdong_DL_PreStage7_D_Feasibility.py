"""Build only the six-variable station cache through the validation boundary."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timedelta
import gzip
import io
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "prestage7_d_outputs"
for key, suffix in (("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp"),
                    ("XDG_CACHE_HOME", "cache"), ("MPLCONFIGDIR", "cache/matplotlib"),
                    ("CUDA_CACHE_PATH", "cache/cuda")):
    os.environ[key] = str(OUT / suffix)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from Nakdong_DL_ApprovedRuntime import (
    ENGINE, PROTOCOL, PROTOCOL_REVIEWED_SHA256, SEEDS, initialize_final_engine,
    ApprovedRunState, SealedChunks, EpochStop, SaveClock, optimizer_step,
    snapshot_training, restore_training, reconcile_best, prediction_records,
    validation_metrics,
)
from Nakdong_DL_RunState import RunSpec, sha256_file, sha256_bytes, canonical_bytes, _atomic_bytes

BATCH, SEED = 512, SEEDS[0]
FIRST = datetime(2013, 11, 11, 12)
PURPOSE = "epoch_feasibility"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    _atomic_bytes(Path(path), canonical_bytes(value))


def array_file(path, **arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    _atomic_bytes(path, buf.getvalue())


def code_hashes():
    names = [Path(__file__).name, "Nakdong_DL_ApprovedRuntime.py", "Nakdong_DL_ApprovedData.py",
             "Nakdong_DL_Preprocessing.py", "Nakdong_DL_RunState.py", "Nakdong_DL_Metrics.py"]
    return {n: sha256_file(HERE / n) for n in names}


def prepare():
    from Nakdong_DL_ApprovedData import approved_context, ApprovedMaterializer, index_path
    from Nakdong_DL_Preprocessing import workbook_readers, index_of, N_TRAIN_VAL, TRAIN_END
    started = time.perf_counter()
    audit, index, prep, proof = approved_context()
    stations = audit["schema"]["expected_station_order"]
    contract = {"proof": proof, "code_sha256": code_hashes(), "horizon": 1,
                "stations": stations, "test": "NOT_PARSED", "n_hours": N_TRAIN_VAL}
    dest = OUT / "data"
    contract_path = dest / "contract.json"
    if contract_path.exists() and read(contract_path) != contract:
        raise RuntimeError("Preparation contract changed; do not mix caches")
    write(contract_path, contract)
    if (dest / "manifest.json").exists():
        manifest = read(dest / "manifest.json")
        for name, digest in manifest["files"].items():
            if sha256_file(dest / name) != digest:
                raise RuntimeError(f"Cache changed: {name}")
        print("PREPARE_ALREADY_COMPLETE", flush=True)
        return
    rows = {split: [] for split in ("Training", "Validation")}
    probes = {s: {} for s in stations}
    station_ids = {s: i for i, s in enumerate(stations)}
    previous = {}
    with gzip.open(index_path(1, index["output_files"]["1"]), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            split, station = row["Split"], row["Station"]
            origin, target, start = map(index_of, (row["Origin_Time"], row["Target_Time"], row["Input_Start"]))
            if split not in rows or row["Forecast_Horizon"] != "1":
                raise ValueError("Sealed index horizon/split mismatch")
            if not (start == origin-23 and target == origin+1 and start >= 0 and target < N_TRAIN_VAL):
                raise ValueError("Invalid time relationship")
            if (split == "Training") != (datetime.fromisoformat(row["Target_Time"]) <= TRAIN_END):
                raise ValueError("Target split mismatch")
            if row["Input_End"] != row["Origin_Time"] or any(row[k] != "True" for k in ("Kalman_24h_Complete", "Raw_Target_Available")):
                raise ValueError("Eligibility mismatch")
            pair = (station, split)
            if origin <= previous.get(pair, -1):
                raise ValueError("Duplicate or reversed origin")
            previous[pair] = origin
            rows[split].append((station_ids[station], origin))
            probes[station].setdefault(split, row)
    arrays = {s: np.asarray(v, dtype=np.int32) for s, v in rows.items()}
    del rows
    for split, a in arrays.items():
        if len(a) != index["counts"]["1"][split]:
            raise ValueError("Incomplete index")
    array_file(dest / "indices.npz", **arrays)
    files = {"indices.npz": sha256_file(dest / "indices.npz")}
    timings, checks = {}, 0
    with workbook_readers() as books:
        materializer = ApprovedMaterializer(prep, books)
        for sid, station in enumerate(stations):
            filename = f"station_{sid:02d}.npz"
            receipt_path = dest / f"station_{sid:02d}.json"
            if receipt_path.exists():
                receipt = read(receipt_path)
                if sha256_file(dest / filename) != receipt["sha256"]:
                    raise RuntimeError("Station cache changed")
                files[filename] = receipt["sha256"]
                timings[station] = receipt["seconds"]
                checks += receipt["checks"]
                continue
            t = time.perf_counter()
            materializer.load_station(station)
            kal = ((materializer.kalman-materializer.kal_mean)/materializer.kal_scale).astype(np.float32)
            raw = materializer.raw.copy()
            station_checks = 0
            for row in probes[station].values():
                origin, target = index_of(row["Origin_Time"]), index_of(row["Target_Time"])
                ids = np.arange(origin-23, origin+1)
                x = kal[ids]
                ref, y, _ = materializer.example(row, "M1")
                p = prep["scalers"]["target_by_horizon"]["1"]
                if not np.array_equal(ref, x) or not np.array_equal(y, np.array([(raw[target]-p["mean"])/p["scale"]], np.float32)):
                    raise AssertionError("Cache differs from approved reference")
                station_checks += 1
            # Validate every eligible row, not just the equivalence probes.
            finite = np.isfinite(kal).all(axis=1).astype(np.int64)
            prefix = np.r_[0, np.cumsum(finite)]
            for a in arrays.values():
                subset = a[a[:,0] == sid]
                origins = subset[:,1]
                if not np.all(prefix[origins+1]-prefix[origins-23] == 24) or not np.isfinite(raw[origins+1]).all():
                    raise ValueError("Invalid eligible Kalman/Raw sample")
            array_file(dest / filename, kalman=kal, raw=raw)
            files[filename] = sha256_file(dest / filename)
            timings[station] = time.perf_counter()-t
            checks += station_checks
            write(receipt_path, {"sha256": files[filename], "seconds": timings[station], "checks": station_checks})
            print(f"CACHE {sid+1}/19 {station} {timings[station]:.1f}s reference_checks={station_checks}", flush=True)
    coverage = {s: {"count": len(a),
                   "by_station": {station: int(np.sum(a[:,0]==i)) for i,station in enumerate(stations)}} for s,a in arrays.items()}
    write(dest / "manifest.json", {**contract, "files": files, "counts_all_horizons": index["counts"],
          "index_sha256": index["output_files"]["1"]["sha256"], "coverage": coverage,
          "feature_order_sha256": sha256_bytes(canonical_bytes(prep["feature_order"]["kalman_6"])),
          "target_scaler": prep["scalers"]["target_by_horizon"]["1"], "cache_reference_checks": checks,
          "prepare_invocation_seconds": time.perf_counter()-started, "station_prepare_seconds": timings,
          "status": "PASS"})
    print("PREPARATION_PASS", coverage, flush=True)

if __name__ == "__main__":
    prepare()

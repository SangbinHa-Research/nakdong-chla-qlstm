"""Full eligible Kalman-only M2 data for independent Stage-9 Confirm.

Read only the Kalman features, raw target and paired station-hour index.  All new index artifacts stay under M2.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
import gzip
import io
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DL = HERE.parent
ROOT = DL.parent
COMMON = DL / "00_Common"
OUT = HERE / "confirm_outputs"
CONFIG = HERE / "M2_Confirm_Config.json"
sys.path.insert(0, str(COMMON))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from Nakdong_DL_RunState import _atomic_bytes, canonical_bytes, sha256_file, sha256_bytes
import M2_Pilot_Data as pilot_data
import Nakdong_DL_ApprovedRuntime as rt

CACHE = COMMON / "prestage7_d_outputs/data"
FIRST = datetime(2013, 11, 11, 12)
TRAIN_END = int((datetime(2021, 12, 31, 23) - FIRST).total_seconds() / 3600)
HORIZONS = (1, 6, 12, 24)
SPLITS = ("Training", "Validation")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise RuntimeError(detail)


def write(path: Path, obj: object) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("M2 Stage9 writes only under M2/confirm_outputs")
    _atomic_bytes(path, canonical_bytes(obj))


def hour(value: str) -> int:
    delta = datetime.fromisoformat(value) - FIRST
    require(delta.total_seconds() % 3600 == 0, "Non-hourly index timestamp")
    return int(delta.total_seconds() / 3600)


def check_pilot() -> dict:
    pointer = read(HERE / "pilot_outputs/latest_suite.json")
    run = (HERE / "pilot_outputs" / pointer["relative_directory"]).resolve()
    require(run.is_relative_to((HERE / "pilot_outputs").resolve()), "Pilot result outside M2")
    result_path, audit_path = run / "result.json", run / "postrun_audit.json"
    result, audit = read(result_path), read(audit_path)
    require(sha256_file(result_path) == pointer["result_sha256"]
            and result["status"] == "STAGE7_M2_PASS" and result["test"] == "SEALED"
            and len(result["cases"]) == 4 and len(result["recovery"]) == 2
            and audit["status"] == "PASS" and audit["source_result_sha256"] == sha256_file(result_path),
            "M2 Stage7 Pilot or independent audit missing")
    return {"result_sha256": sha256_file(result_path), "audit_sha256": sha256_file(audit_path)}


def config() -> dict:
    c = read(CONFIG)
    fixed = {"model": "M2", "stage": 9, "confirm_training_enabled": True,
             "test": "SEALED", "horizons": list(HORIZONS), "seeds": [20261012],
             "lookback": 24, "input_dim": 6, "n_qubits": 4, "circuit_depth": 1,
             "hidden_dim": 4, "entanglement_offsets": [1], "batch_size": 512,
             "optimizer": "Adam", "lr": 0.001, "clip_norm": 1.0,
             "dtype": "float32", "shuffle": False, "drop_last": False,
             "sample_policy": "all_eligible_Kalman24x6_and_future_Raw_per_horizon",
             "save_interval_seconds": 300, "epoch_stop": rt.policy()["epoch_stop"],
             "max_epochs": None, "queue_order": "horizon_then_seed", "max_gpu_jobs": 1}
    for key, expected in fixed.items():
        require(c.get(key) == expected, f"Unapproved M2 setting: {key}")
    return c


def code_hashes() -> dict:
    names = ("M2_Confirm.py", "M2_Confirm_Data.py", "M2_Confirm_Checks.py",
             "M2_Confirm_Config.json", "run_m2_confirm.ps1", "run_m2_confirm_wsl.sh")
    return {name: sha256_file(HERE / name) for name in names}


def verify_prerequisites() -> dict:
    config()
    alignment = pilot_data.verify_alignment()
    pilot = check_pilot()
    release = read(rt.ENGINE / "RELEASE_MANIFEST.json")
    require(release["release_status"] == "LOCKED_VERIFIED", "Final FastQLSTM release not locked")
    for relative, entry in release["distribution_files"].items():
        path = (rt.ENGINE / relative).resolve()
        require(path.is_relative_to(rt.ENGINE.resolve())
                and sha256_file(path) == entry["sha256"], f"Final engine changed: {relative}")
    require(not (HERE / "evaluation_outputs").exists(), "Test output already present")
    return {"alignment": alignment, "pilot": pilot,
            "final_engine_sha256": release["final_tree_sha256"],
            "protocol_sha256": sha256_file(rt.PROTOCOL)}


class Data:
    def __init__(self, *, require_indices: bool = True):
        self.base = base = read(CACHE / "manifest.json")
        require(base["status"] == "PASS", "Common station cache not verified")
        for relative, expected in base["files"].items():
            require(sha256_file(CACHE / relative) == expected, f"Common station cache changed: {relative}")
        self.n_hours = int(base["n_hours"])
        self.stations = list(base["stations"])
        require(len(self.stations) == 19, "Expected 19 stations")
        self.prep = read(COMMON / "preprocessing_outputs/preprocessing_manifest.json")
        self.index = read(COMMON / "common_index_outputs/common_index_manifest.json")
        require(sha256_file(COMMON / "preprocessing_outputs/preprocessing_manifest.json") ==
                base["proof"]["historical_scaler_sha256"], "Training-only scaler changed")
        require(sha256_file(COMMON / "common_index_outputs/common_index_manifest.json") ==
                base["proof"]["index_manifest_sha256"], "Common index manifest changed")
        self.kal, self.raw = [], []
        for sid in range(19):
            with np.load(CACHE / f"station_{sid:02d}.npz", allow_pickle=False) as z:
                self.kal.append(z["kalman"].copy())
                self.raw.append(z["raw"].copy())
        self.kal = np.concatenate(self.kal)
        self.raw = np.concatenate(self.raw)
        require(self.kal.shape == (19 * self.n_hours, 6)
                and self.raw.shape == (19 * self.n_hours,), "Kalman/Raw cache schema mismatch")
        self.indices = {}
        if require_indices:
            manifest_path = OUT / "data/manifest.json"
            manifest = read(manifest_path)
            require(manifest["status"] == "PASS" and manifest["model"] == "M2"
                    and manifest["test"] == "SEALED"
                    and manifest["data_code_sha256"] == sha256_file(Path(__file__))
                    and manifest["base_cache_sha256"] == sha256_file(CACHE / "manifest.json"),
                    "M2 full-data provenance changed")
            for h in HORIZONS:
                path = OUT / f"data/indices_h{h:02d}.npz"
                require(sha256_file(path) == manifest["files"][path.name], f"M2 h={h} index changed")
                common = COMMON / f"common_index_outputs/common_index_h{h:02d}_train_validation.csv.gz"
                require(sha256_file(common) == self.index["output_files"][str(h)]["sha256"],
                        f"Common h={h} index changed")
                with np.load(path, allow_pickle=False) as z:
                    self.indices[h] = {split: z[split].copy() for split in SPLITS}
                for split in SPLITS:
                    require(len(self.indices[h][split]) == self.index["counts"][str(h)][split],
                            "Full eligible sample count mismatch")
            self.manifest = manifest

    def batch_rows(self, ids: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
        require(h in HORIZONS and ids.ndim == 2 and ids.shape[1] == 2, "Invalid M2 batch ids")
        hours = ids[:, 0] * self.n_hours + ids[:, 1]
        windows = hours[:, None] + np.arange(-23, 1)[None, :]
        x = np.ascontiguousarray(self.kal[windows])
        param = self.prep["scalers"]["target_by_horizon"][str(h)]
        y = ((self.raw[hours + h] - param["mean"]) / param["scale"]).astype(np.float32)[:, None]
        require(x.shape == (len(ids), 24, 6) and y.shape == (len(ids), 1)
                and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid Kalman-only batch")
        return x, y

    def batch(self, h: int, split: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        require(split in SPLITS and 0 <= start < end <= len(self.indices[h][split]),
                "Test or invalid batch request")
        return self.batch_rows(self.indices[h][split][start:end], h)

    def metadata(self, h: int, split: str) -> list[dict]:
        require(split in SPLITS and h in HORIZONS, "Test or invalid metadata request")
        result = []
        for sid, origin in self.indices[h][split]:
            t = FIRST + timedelta(hours=int(origin))
            result.append({"Station": self.stations[int(sid)], "Origin_Time": str(t),
                           "Target_Time": str(t + timedelta(hours=h)),
                           "Forecast_Horizon": h, "Split": split,
                           "Raw_Target_Original": float(self.raw[int(sid) * self.n_hours + int(origin) + h])})
        return result


def prepare() -> None:
    alignment = pilot_data.verify_alignment()
    pilot = check_pilot()
    target = OUT / "data/manifest.json"
    if target.exists():
        Data()
        print("M2_STAGE9_DATA_ALREADY_VERIFIED", flush=True)
        return
    d = Data(require_indices=False)
    files, counts = {}, {}
    for h in HORIZONS:
        path = COMMON / f"common_index_outputs/common_index_h{h:02d}_train_validation.csv.gz"
        require(sha256_file(path) == d.index["output_files"][str(h)]["sha256"],
                "Common index hash mismatch")
        grouped = {split: [] for split in SPLITS}
        last = (-1, -1)
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                split = row["Split"]
                require(split in SPLITS and row["Station"] in d.stations,
                        "Unexpected split or station; Test remains sealed")
                sid, origin = d.stations.index(row["Station"]), hour(row["Origin_Time"])
                require((sid, origin) > last, "Common index not strictly chronological")
                last = (sid, origin)
                require(int(row["Forecast_Horizon"]) == h and hour(row["Target_Time"]) == origin + h
                        and hour(row["Input_Start"]) == origin - 23
                        and row["Input_End"] == row["Origin_Time"]
                        and origin >= 23 and origin + h < d.n_hours
                        and (split == "Training") == (origin + h <= TRAIN_END)
                        and row["Kalman_24h_Complete"] == "True"
                        and row["Raw_Target_Available"] == "True", "Invalid eligible row")
                # Read only the columns defining the paired forecast sample.
                grouped[split].append((sid, origin))
        arrays = {split: np.asarray(grouped[split], dtype=np.int32) for split in SPLITS}
        for split, ids in arrays.items():
            require(len(ids) == d.index["counts"][str(h)][split], "Eligible count mismatch")
            for sid in range(19):
                origins = ids[ids[:, 0] == sid][:, 1]
                start = sid * d.n_hours
                valid_kal = np.isfinite(d.kal[start:start + d.n_hours]).all(axis=1)
                prefix = np.r_[0, np.cumsum(valid_kal)]
                require(np.all(prefix[origins + 1] - prefix[origins - 23] == 24)
                        and np.isfinite(d.raw[start + origins + h]).all(),
                        "Common index eligibility disagrees with Kalman/Raw cache")
        d.indices[h] = arrays
        output = OUT / f"data/indices_h{h:02d}.npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        _atomic_bytes(output, buf.getvalue())
        files[output.name] = sha256_file(output)
        counts[str(h)] = {split: len(arrays[split]) for split in SPLITS}
        print(f"M2_INDEX h={h} {counts[str(h)]}", flush=True)

    pointer = read(HERE / "pilot_outputs/prepared.json")
    pilot_dir = HERE / "pilot_outputs" / pointer["relative_directory"]
    pilot_manifest = read(pilot_dir / "manifest.json")
    require(sha256_file(pilot_dir / "manifest.json") == pointer["sha256"]
            and sha256_file(pilot_dir / "windows.npz") == pilot_manifest["windows_sha256"],
            "M2 Pilot sample changed")
    compared = 0
    with np.load(pilot_dir / "windows.npz", allow_pickle=False) as z:
        for h in HORIZONS:
            for split in SPLITS:
                meta = pilot_manifest["metadata"][str(h)][split]
                ids = np.asarray([(d.stations.index(item["Station"]), hour(item["Origin_Time"]))
                                  for item in meta], np.int32)
                x, y = d.batch_rows(ids, h)
                require(np.array_equal(x, z[f"h{h}_{split}_x"])
                        and np.array_equal(y, z[f"h{h}_{split}_y"]),
                        "M2 full-data cache differs from independent Excel Pilot windows")
                compared += len(ids)
    manifest = {"status": "PASS", "model": "M2", "test": "SEALED",
                "files": files, "counts": counts, "proof": d.base["proof"],
                "base_cache_sha256": sha256_file(CACHE / "manifest.json"),
                "data_code_sha256": sha256_file(Path(__file__)),
                "feature_order_sha256": sha256_bytes(canonical_bytes(d.prep["feature_order"]["kalman_6"])),
                "pilot": pilot, "alignment": alignment,
                "pilot_windows_bitwise_equal": compared,
                "source_proof": pilot_manifest["proof"]}
    write(target, manifest)
    print(f"M2_STAGE9_DATA_PASS pilot_windows={compared}", flush=True)


if __name__ == "__main__":
    prepare()

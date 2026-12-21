"""M2-only bounded Stage-7 samples from the approved common index.

Inputs are limited to the six Kalman variables.  The
common workbook reader checks source alignment, but only the six Kalman
columns are materialized for M2.  Test remains sealed.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import gzip
import io
import json
import os
from pathlib import Path
import sys
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DL = HERE.parent
ROOT = DL.parent
COMMON = DL / "00_Common"
OUT = HERE / "pilot_outputs"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(COMMON))

import numpy as np
from Nakdong_DL_RunState import _atomic_bytes, canonical_bytes, sha256_file, sha256_bytes

HORIZONS = (1, 6, 12, 24)
SPLITS = ("Training", "Validation")
PER_STATION = 27
SAMPLE_COUNT = 19 * PER_STATION
ALIGNMENT = COMMON / "execution_alignment_outputs/current.json"
DESIGN = DL / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3.md"
CLARIFICATION = DL / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3_Approved_Clarifications_20261102.md"
SEED_POLICY = DL / "Nakdong_DL_2x2_Seed_Policy_Amendment_20261021.md"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise RuntimeError(detail)


def write(path: Path, obj: object) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("M2 Pilot may write only under M2/pilot_outputs")
    _atomic_bytes(path, canonical_bytes(obj))


def verify_alignment() -> dict:
    # The release rechecks freshly prepared inputs separately from the original experiment's approvals.
    portable = COMMON / "distribution_inputs.json"
    if portable.is_file():
        from Nakdong_DL_ApprovedRuntime import distribution_alignment
        return distribution_alignment("M2")
    # The original author workspace uses a separate historical approval record.
    record = read(ALIGNMENT)
    require(record["status"] == "READY_FOR_STAGE7_PILOT" and record["test"] == "SEALED"
            and record["final_training_enabled"] is False, "Common Stage-7 gate not valid")
    design_key = DESIGN.relative_to(ROOT).as_posix()
    changed = []
    for relative, expected in record["files"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(), f"Missing approved file: {relative}")
        if sha256_file(path) != expected:
            changed.append(relative)
    # The historical alignment predates the approved seed-policy edit to v3.
    # This precise, already-documented drift is recorded; no other mismatch is accepted.
    require(changed == [design_key], f"Unapproved alignment drift: {changed}")
    require(CLARIFICATION.is_file() and SEED_POLICY.is_file(), "Approved amendments missing")
    wording = CLARIFICATION.read_text(encoding="utf-8")
    require("M2도 Kalman 6변수 입력으로 별도 Pilot·학습·검증을 수행한다" in wording
            and "기존 모델의 가중치를 M2에 복사하지 않는다" in wording
            and "M2는 8단계 HPO를 하지 않는다" in wording,
            "M2 independent FastQLSTM rule missing")
    return {"alignment_sha256": sha256_file(ALIGNMENT),
            "historical_design_sha256": record["files"][design_key],
            "current_design_sha256": sha256_file(DESIGN),
            "clarification_sha256": sha256_file(CLARIFICATION),
            "seed_policy_sha256": sha256_file(SEED_POLICY),
            "historical_drift": changed}


def prepare() -> None:
    # Preparation runs with the read-only Excel stack on Windows.  The WSL
    # CUDA worker imports only the resulting sealed arrays, not openpyxl.
    import Nakdong_DL_ApprovedData as data
    alignment = verify_alignment()
    audit, index, prep, proof = data.approved_context()
    stations = audit["schema"]["expected_station_order"]
    require(len(stations) == 19, "Expected 19 stations")
    chosen: dict[tuple[int, str], list[dict]] = {}
    for h in HORIZONS:
        per_station = {s: {split: [] for split in SPLITS} for s in stations}
        path = data.index_path(h, index["output_files"][str(h)])
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                split, station = row["Split"], row["Station"]
                data.require_split(split)
                require(station in per_station and int(row["Forecast_Horizon"]) == h,
                        "Common index station/horizon mismatch")
                if len(per_station[station][split]) < PER_STATION:
                    per_station[station][split].append(row)
        for split in SPLITS:
            require(all(len(per_station[s][split]) == PER_STATION for s in stations),
                    f"Insufficient M2 diagnostic rows: h={h} split={split}")
            chosen[h, split] = [row for s in stations for row in per_station[s][split]]
            require(len(chosen[h, split]) == SAMPLE_COUNT, "Diagnostic sample count mismatch")

    xs = {(h, split): [] for h in HORIZONS for split in SPLITS}
    ys = {(h, split): [] for h in HORIZONS for split in SPLITS}
    metadata = {str(h): {split: [] for split in SPLITS} for h in HORIZONS}
    with data.workbook_readers() as books:
        materializer = data.ApprovedMaterializer(prep, books)
        for station in stations:
            for h in HORIZONS:
                for split in SPLITS:
                    for row in chosen[h, split]:
                        if row["Station"] != station:
                            continue
                        x, y, meta = materializer.example(row, "M2")
                        require(x.shape == (24, 6) and y.shape == (1,)
                                and x.dtype == y.dtype == np.float32
                                and np.isfinite(x).all() and np.isfinite(y).all(),
                                f"Invalid M2-only sample: h={h} split={split}")
                        require(meta["Split"] == split and meta["Forecast_Horizon"] == h,
                                "Sample metadata mismatch")
                        origin = datetime.fromisoformat(meta["Origin_Time"])
                        target = datetime.fromisoformat(meta["Target_Time"])
                        require(target == origin + timedelta(hours=h), "Noncausal target time")
                        xs[h, split].append(x)
                        ys[h, split].append(y)
                        metadata[str(h)][split].append(meta)
            print(f"M2_PREPARED {station}", flush=True)
    arrays = {}
    for h in HORIZONS:
        for split in SPLITS:
            require(len(xs[h, split]) == len(ys[h, split]) == len(metadata[str(h)][split]) == SAMPLE_COUNT,
                    "Prepared array/metadata coverage mismatch")
            arrays[f"h{h}_{split}_x"] = np.stack(xs[h, split])
            arrays[f"h{h}_{split}_y"] = np.stack(ys[h, split])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    destination = OUT / "samples" / run_id
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    _atomic_bytes(destination / "windows.npz", payload.getvalue())
    feature_order = prep["feature_order"]["kalman_6"]
    require(len(feature_order) == 6, "M2 feature order must be Kalman-only")
    manifest = {"status": "PASS", "model": "M2", "test": "SEALED",
                "scope": "bounded Stage7 diagnostic only; not full-data Training",
                "sample_selection": "first 27 eligible chronological rows per station, split and horizon",
                "sample_count_per_split_horizon": SAMPLE_COUNT,
                "input_features": feature_order, "input_dim": 6,
                "stations": stations, "metadata": metadata, "proof": proof,
                "alignment": alignment,
                "feature_order_sha256": sha256_bytes(canonical_bytes(feature_order)),
                "index_sha256": {str(h): index["output_files"][str(h)]["sha256"] for h in HORIZONS},
                "target_scalers": prep["scalers"]["target_by_horizon"],
                "source_code_sha256": sha256_file(Path(__file__)),
                "windows_sha256": sha256_file(destination / "windows.npz")}
    write(destination / "manifest.json", manifest)
    write(OUT / "prepared.json", {"relative_directory": destination.relative_to(OUT).as_posix(),
                                  "sha256": sha256_file(destination / "manifest.json")})
    print(f"M2_PREPARATION_PASS {destination}", flush=True)


if __name__ == "__main__":
    prepare()

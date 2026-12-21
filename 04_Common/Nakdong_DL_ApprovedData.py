"""Read-only approved data adapter; historical candidate scalers are preserved."""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path, PureWindowsPath

import numpy as np

from Nakdong_DL_ApprovedRuntime import (
    HERE, HORIZONS, PROTOCOL, PROTOCOL_REVIEWED_SHA256, require_purpose,
    require_split, policy,
)
from Nakdong_DL_Preprocessing import (
    KALMAN_COLUMNS, SOURCES, WindowMaterializer, workbook_readers, COMMON_DATA,
    FIRST, TRAIN_END, VAL_END, HOUR,
)
from Nakdong_DL_RunState import sha256_file


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_path(horizon, entry):
    if horizon not in HORIZONS:
        raise ValueError("Invalid horizon")
    expected = f"common_index_h{horizon:02d}_train_validation.csv.gz"
    # Resolve under the current checkout rather than using a Windows path in WSL.
    if PureWindowsPath(entry["path"]).name != expected:
        raise ValueError("Unexpected common index filename")
    return COMMON_DATA / "common_index_outputs" / expected


def approved_context():
    """Verify actual byte hashes; no Excel cells/Test values are parsed here."""
    if sha256_file(PROTOCOL) != PROTOCOL_REVIEWED_SHA256:
        raise RuntimeError("Protocol changed; approved execution contract needs review")
    audit_path = COMMON_DATA / "audit_outputs/data_audit.json"
    idx_path = COMMON_DATA / "common_index_outputs/common_index_manifest.json"
    prep_path = COMMON_DATA / "preprocessing_outputs/preprocessing_manifest.json"
    audit, index, prep = map(read_json, (audit_path, idx_path, prep_path))
    if audit["audit_status"] != "PASS" or index["status"] != "PASS":
        raise RuntimeError("Data audit/index must be PASS")
    if prep["status"] != "PASS_CANDIDATES_NOT_LOCKED":
        raise RuntimeError("Expected reviewed historical scaler artifact")
    if index["stage2_audit_sha256"] != sha256_file(audit_path):
        raise RuntimeError("Audit/index dependency changed")
    if prep["stage2_audit_sha256"] != sha256_file(audit_path) or prep["stage3_manifest_sha256"] != sha256_file(idx_path):
        raise RuntimeError("Preprocessing dependency changed")
    if len(audit["schema"]["expected_station_order"]) != 19:
        raise RuntimeError("Expected 19 stations")
    hashes = {}
    for name, path in SOURCES.items():
        current = sha256_file(path)
        if any(current != ref for ref in (audit["inputs"][name]["sha256"],
                                          index["input_sha256"][name], prep["source_sha256"][name])):
            raise RuntimeError(f"Input changed: {name}")
        hashes[name] = current
    for h in HORIZONS:
        entry = index["output_files"][str(h)]
        actual = sha256_file(index_path(h, entry))
        if actual != entry["sha256"] or actual != prep["stage3_index_sha256"][str(h)]:
            raise RuntimeError(f"Index changed: h={h}")
    return audit, index, prep, {
        "source_sha256": hashes, "index_manifest_sha256": sha256_file(idx_path),
        "historical_scaler_sha256": sha256_file(prep_path),
        "protocol_sha256": PROTOCOL_REVIEWED_SHA256,
        "selection": "Six standardized Kalman features",
        "policy": policy(),
    }


class ApprovedMaterializer(WindowMaterializer):
    """Read the approved six-variable windows with training-only scalers."""
    def __init__(self, manifest, books):
        self.manifest, self.books = manifest, books
        self.station, self.kalman, self.raw = None, None, None
        if tuple(manifest["feature_order"]["kalman_6"]) != KALMAN_COLUMNS:
            raise ValueError("Feature schema mismatch")
        def params(key, names):
            mean = np.asarray([manifest["scalers"][key][n]["mean"] for n in names], dtype=np.float64)
            scale = np.asarray([manifest["scalers"][key][n]["scale"] for n in names], dtype=np.float64)
            if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("Invalid Training scaler")
            return mean, scale
        self.kal_mean, self.kal_scale = params("kalman", KALMAN_COLUMNS)

    def example(self, row, model):
        require_split(row["Split"])
        from datetime import datetime
        target = datetime.fromisoformat(row["Target_Time"])
        wanted = "Training" if FIRST <= target <= TRAIN_END else "Validation" if TRAIN_END < target <= VAL_END else None
        if wanted != row["Split"] or int(row["Forecast_Horizon"]) not in HORIZONS:
            raise ValueError("Invalid target-time split/horizon")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x, y, meta = super().example(row, model)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite standardized sample")
        return x, y, meta


def batch_ranges(count, batch_size, next_batch=0):
    """No drop_last; resume cursor denotes the NEXT complete batch to execute."""
    if any(type(v) is not int for v in (count, batch_size, next_batch)) or count <= 0 or batch_size <= 0:
        raise ValueError("Positive integer count and batch_size required")
    total = (count + batch_size - 1) // batch_size
    if not 0 <= next_batch <= total:
        raise ValueError("Invalid resume cursor")
    for b in range(next_batch, total):
        yield b, b * batch_size, min((b + 1) * batch_size, count)


def order_contract(index, horizon, split, batch_size):
    """Deterministic existing index order for c/d; final training order not chosen."""
    require_split(split)
    if horizon not in HORIZONS or type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Invalid horizon/batch")
    return {"policy": "common_index_station_time_order", "horizon": horizon,
            "split": split, "batch_size": batch_size, "drop_last": False,
            "count": index["counts"][str(horizon)][split],
            "index_sha256": index["output_files"][str(horizon)]["sha256"]}


def stream_batches(rows, materializer, *, model, contract, next_batch=0):
    """Checked streaming order. Exhaust the iterator to verify full coverage.

    Cursor resume rescans CSV metadata but does not rematerialize prior windows.
    The station and timestamp order in the source index is preserved.
    """
    require_split(contract["split"])
    if contract["drop_last"] is not False or contract["policy"] != "common_index_station_time_order":
        raise ValueError("Unapproved order/drop-last")
    count, size = contract["count"], contract["batch_size"]
    list_ranges = batch_ranges(count, size, next_batch)
    next_range = next(list_ranges, None)
    seen, xs, ys, metas = 0, [], [], []
    previous_station, previous_origin = None, None
    closed_stations = set()
    for row in rows:
        if row["Split"] != contract["split"]:
            continue
        if int(row["Forecast_Horizon"]) != contract["horizon"]:
            raise ValueError("Mixed horizon index")
        station, origin = row["Station"], row["Origin_Time"]
        if station != previous_station:
            if station in closed_stations:
                raise ValueError("Revisited station in common index")
            if previous_station is not None:
                closed_stations.add(previous_station)
            previous_station, previous_origin = station, None
        if previous_origin is not None and origin <= previous_origin:
            raise ValueError("Duplicate/reversed common-index origin")
        previous_origin = origin
        position, seen = seen, seen + 1
        if seen > count:
            raise ValueError("Extra eligible rows")
        if next_range is None or position < next_range[1]:
            continue
        x, y, meta = materializer.example(row, model, "raw")
        xs.append(x); ys.append(y); metas.append(meta)
        if seen == next_range[2]:
            yield next_range[0] + 1, np.stack(xs), np.stack(ys), metas
            xs, ys, metas = [], [], []
            next_range = next(list_ranges, None)
    if seen != count or next_range is not None or xs:
        raise ValueError("Missing eligible rows/incomplete epoch")


def iter_approved_batches(model, horizon, split, batch_size, *, purpose,
                          next_batch=0, resume_order=None):
    require_purpose(purpose)
    require_split(split)
    if model not in {"M1", "M2"}:
        raise ValueError("Expected M1 or M2")
    _, index, prep, _ = approved_context()
    contract = order_contract(index, horizon, split, batch_size)
    if (next_batch and resume_order is None) or (resume_order is not None and resume_order != contract):
        raise ValueError("Resume requires identical index/order/batch contract")
    path = index_path(horizon, index["output_files"][str(horizon)])
    with workbook_readers() as books, gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from stream_batches(csv.DictReader(stream), ApprovedMaterializer(prep, books),
                                  model=model, contract=contract, next_batch=next_batch)

"""Training-only scaler fitting and window materialization for the two study models.

This module reads the input workbooks through the validation boundary.
The input and target scalers use training samples only.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import platform
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Iterator

import numpy as np
from openpyxl import __version__ as openpyxl_version
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NAKDONG_DATA", HERE.parents[1] / "Zenodo2")).resolve()
WORK = Path(os.environ.get("NAKDONG_OUT", HERE.parents[1] / "runs" / "preparation")).resolve()
STAGED = HERE.name == "00_Common" and HERE.parent.name == "06_DL"
COMMON_DATA = HERE if STAGED else ROOT / "02_Kalman_Data/Common"
OUT = (HERE if STAGED else WORK / "02_Kalman_Data/Common") / "preprocessing_outputs"
AUDIT_FILE = COMMON_DATA / "audit_outputs/data_audit.json"
INDEX_MANIFEST = COMMON_DATA / "common_index_outputs/common_index_manifest.json"
SCALER_FILE = OUT / "preprocessing_manifest.json"
SOURCES = {
    "Kalman": (HERE.parents[1] / "01_Kalman/Nakdong" if STAGED else ROOT / "02_Kalman_Data") / "Nakdong_Kalman.xlsx",
    "Raw": (HERE.parents[1] / "01_Kalman/Nakdong" if STAGED else ROOT / "01_Raw_Data") / "Nakdong_Raw.xlsx",
}
FIRST = datetime(2013, 11, 11, 12)
TRAIN_END = datetime(2021, 12, 31, 23)
VAL_END = datetime(2023, 12, 31, 23)
HOUR = timedelta(hours=1)
N_TRAIN = int((TRAIN_END - FIRST) / HOUR) + 1
N_TRAIN_VAL = int((VAL_END - FIRST) / HOUR) + 1
HORIZONS = (1, 6, 12, 24)
LOOKBACK = 24
KALMAN_COLUMNS = (
    "Water Temperature (°C)", "pH (dimensionless)",
    "Electrical Conductivity (μS/cm)", "Dissolved Oxygen (mg/L)",
    "Total Organic Carbon (mg/L)", "Chlorophyll-a (mg/m³)",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_of(value: str | datetime) -> int:
    when = datetime.fromisoformat(value) if isinstance(value, str) else value
    delta = when - FIRST
    if delta.total_seconds() % 3600:
        raise RuntimeError(f"Non-hourly timestamp: {when}")
    return int(delta / HOUR)


def finite_float(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric measurement")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite numeric measurement")
    return number


class Moments:
    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.third_moment = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.negative = 0
        self.zero = 0

    def add(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        delta_n = delta / self.n
        term = delta * delta_n * (self.n - 1)
        self.third_moment += term * delta_n * (self.n - 2) - 3 * delta_n * self.m2
        self.m2 += term
        self.mean += delta_n
        self.minimum = min(self.minimum, x)
        self.maximum = max(self.maximum, x)
        self.negative += x < 0
        self.zero += x == 0

    def result(self) -> dict:
        if not self.n:
            raise RuntimeError("A scaler has no Training observations")
        variance = max(self.m2 / self.n, 0.0)
        observed_std = math.sqrt(variance)
        skew = math.sqrt(self.n) * self.third_moment / self.m2**1.5 if self.n >= 3 and self.m2 > 0 else None
        return {
            "count": self.n, "mean": self.mean, "population_std": observed_std,
            "scale": observed_std if observed_std > 0 else 1.0,
            "zero_variance": observed_std == 0,
            "min": self.minimum, "max": self.maximum,
            "negative": self.negative, "zero": self.zero,
            "population_skewness": skew,
        }


def preflight() -> tuple[dict, dict, dict[str, str]]:
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    index_manifest = json.loads(INDEX_MANIFEST.read_text(encoding="utf-8"))
    if audit["audit_status"] != "PASS" or index_manifest["status"] != "PASS":
        raise RuntimeError("Stages 2 and 3 must both be PASS")
    if index_manifest["stage2_audit_sha256"] != file_sha256(AUDIT_FILE):
        raise RuntimeError("Stage 2 audit changed after Stage 3")
    hashes = {name: file_sha256(path) for name, path in SOURCES.items()}
    for name, current in hashes.items():
        if current != audit["inputs"][name]["sha256"] or current != index_manifest["input_sha256"][name]:
            raise RuntimeError(f"{name} Excel changed since the audit/index steps")
    if tuple(audit["schema"]["workbooks"]["Kalman"]["headers"][1:]) != KALMAN_COLUMNS:
        raise RuntimeError("Kalman feature order/units changed")
    if tuple(audit["schema"]["workbooks"]["Raw"]["headers"][1:]) != KALMAN_COLUMNS:
        raise RuntimeError("Raw target column changed")
    for h in HORIZONS:
        entry = index_manifest["output_files"][str(h)]
        path = INDEX_MANIFEST.parent / Path(entry["path"]).name
        if not path.is_file() or file_sha256(path) != entry["sha256"]:
            raise RuntimeError(f"h={h} common index changed")
    return audit, index_manifest, hashes


def training_masks(index_manifest: dict, stations: list[str]) -> tuple[dict, dict, dict]:
    # Difference arrays mark the union of every Training input window. A row
    # repeated in many overlapping windows is still fitted exactly once.
    coverage_diff = {station: np.zeros(N_TRAIN + 1, dtype=np.int32) for station in stations}
    target_mask = {h: {station: np.zeros(N_TRAIN, dtype=np.bool_) for station in stations}
                   for h in HORIZONS}
    found = {h: 0 for h in HORIZONS}
    for h in HORIZONS:
        path = INDEX_MANIFEST.parent / Path(index_manifest["output_files"][str(h)]["path"]).name
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["Split"] != "Training":
                    continue
                station = row["Station"]
                if station not in coverage_diff:
                    raise RuntimeError(f"Unknown station in h={h} index: {station}")
                start = index_of(row["Input_Start"])
                origin = index_of(row["Origin_Time"])
                target = index_of(row["Target_Time"])
                if not (0 <= start <= origin < target < N_TRAIN and origin - start == LOOKBACK - 1 and target - origin == h):
                    raise RuntimeError(f"h={h} invalid Training time relationship")
                coverage_diff[station][start] += 1
                coverage_diff[station][origin + 1] -= 1
                if target_mask[h][station][target]:
                    raise RuntimeError(f"Duplicate h={h} Training target: {station}, {row['Target_Time']}")
                target_mask[h][station][target] = True
                found[h] += 1
        if found[h] != index_manifest["counts"][str(h)]["Training"]:
            raise RuntimeError(f"h={h} Training count differs from Stage 3 manifest")
    coverage = {}
    for station, diff in coverage_diff.items():
        running = np.cumsum(diff[:-1])
        if np.any(running < 0):
            raise RuntimeError(f"Invalid coverage difference array: {station}")
        coverage[station] = running > 0
    return coverage, target_mask, found


def fit_scalers(audit: dict, index_manifest: dict, input_hashes: dict) -> dict:
    started = perf_counter()
    stations = audit["schema"]["expected_station_order"]
    coverage, target_mask, training_samples = training_masks(index_manifest, stations)
    print("Training-only masks ready", flush=True)
    kal_stats = [Moments() for _ in KALMAN_COLUMNS]
    target_stats = {h: Moments() for h in HORIZONS}
    station_rows: dict[str, dict] = {}
    books = {name: load_workbook(path, read_only=True, data_only=True)
             for name, path in SOURCES.items()}
    try:
        for station in stations:
            readers = {name: books[name][station].iter_rows(min_row=2, max_row=N_TRAIN + 1, values_only=True)
                       for name in SOURCES}
            rows_used = 0
            targets = {h: 0 for h in HORIZONS}
            for idx in range(N_TRAIN):
                pair = {name: next(reader, None) for name, reader in readers.items()}
                if any(row is None for row in pair.values()):
                    raise RuntimeError(f"{station} Training source ended early")
                expected = FIRST + idx * HOUR
                if any(row[0] != expected for row in pair.values()):
                    raise RuntimeError(f"{station} Training source time misalignment at {expected}")
                kal, raw = pair["Kalman"], pair["Raw"]
                if coverage[station][idx]:
                    rows_used += 1
                    for stat, value in zip(kal_stats, kal[1:7]):
                        stat.add(finite_float(value))
                for h in HORIZONS:
                    if target_mask[h][station][idx]:
                        target_stats[h].add(finite_float(raw[6]))
                        targets[h] += 1
            station_rows[station] = {"unique_training_input_rows": rows_used,
                                     "training_targets_by_horizon": targets}
            print(f"FIT {len(station_rows)}/19 {station} input_rows={rows_used}", flush=True)
    finally:
        for book in books.values():
            book.close()
    for h in HORIZONS:
        if target_stats[h].n != training_samples[h]:
            raise RuntimeError(f"h={h} target fit count differs from common index")
    kalman = {name: stat.result() for name, stat in zip(KALMAN_COLUMNS, kal_stats)}
    targets = {str(h): target_stats[h].result() for h in HORIZONS}
    unique_rows = sum(item["unique_training_input_rows"] for item in station_rows.values())
    if any(item["count"] != unique_rows for item in kalman.values()):
        raise RuntimeError("Kalman scaler counts disagree")
    return {
        "stage": 4, "status": "PASS_CANDIDATES_NOT_LOCKED",
        "test_seal": "Only Training rows were read for scaler fit. Window generator is capped at Validation end; Test is not accessed.",
        "fit_policy": "Global Kalman: unique station-hour rows in union of h=1,6,12,24 eligible Training input windows. Target: each horizon's eligible Training Raw target hours. No Validation/Test fit.",
        "standard_deviation": "population ddof=0; constant features use scale=1 and are flagged",
        "feature_order": {"kalman_6": list(KALMAN_COLUMNS), "m1_m2_shape": "[B,24,6]"},
        "training_unique_input_rows": unique_rows,
        "training_samples_by_horizon": {str(h): training_samples[h] for h in HORIZONS},
        "station_fit_counts": station_rows,
        "scalers": {"kalman": kalman,
                    "target_by_horizon": targets},
        "source_sha256": input_hashes,
        "stage2_audit_sha256": file_sha256(AUDIT_FILE),
        "stage3_manifest_sha256": file_sha256(INDEX_MANIFEST),
        "stage3_index_sha256": {str(h): index_manifest["output_files"][str(h)]["sha256"] for h in HORIZONS},
        "code_sha256": file_sha256(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "openpyxl": openpyxl_version, "platform": platform.platform()},
        "fit_elapsed_seconds": round(perf_counter() - started, 2),
    }


class WindowMaterializer:
    """Reference loader; keeps only one station's Train/Validation rows in RAM."""

    def __init__(self, manifest: dict, books: dict) -> None:
        self.manifest = manifest
        self.books = books
        self.station: str | None = None
        self.kalman: np.ndarray | None = None
        self.raw: np.ndarray | None = None
        self.kal_mean = np.array([manifest["scalers"]["kalman"][name]["mean"] for name in KALMAN_COLUMNS], dtype=np.float64)
        self.kal_scale = np.array([manifest["scalers"]["kalman"][name]["scale"] for name in KALMAN_COLUMNS], dtype=np.float64)

    def load_station(self, station: str) -> None:
        if self.station == station:
            return
        if station not in self.manifest["station_fit_counts"]:
            raise RuntimeError(f"Unknown station: {station}")
        kalman = np.empty((N_TRAIN_VAL, 6), dtype=np.float64)
        raw = np.empty(N_TRAIN_VAL, dtype=np.float64)
        readers = {name: self.books[name][station].iter_rows(min_row=2, max_row=N_TRAIN_VAL + 1, values_only=True)
                   for name in SOURCES}
        for idx in range(N_TRAIN_VAL):
            pair = {name: next(reader, None) for name, reader in readers.items()}
            if any(row is None for row in pair.values()):
                raise RuntimeError(f"{station} source ended before Validation boundary")
            expected = FIRST + idx * HOUR
            if any(row[0] != expected for row in pair.values()):
                raise RuntimeError(f"{station} source time mismatch at {expected}")
            kal, raw_row = pair["Kalman"], pair["Raw"]
            kalman[idx] = [float(v) if v is not None else np.nan for v in kal[1:7]]
            raw[idx] = float(raw_row[6]) if raw_row[6] is not None else np.nan
        self.station, self.kalman, self.raw = station, kalman, raw

    def example(self, row: dict, model: str) -> tuple[np.ndarray, np.ndarray, dict]:
        if model not in {"M1", "M2"}:
            raise ValueError("Expected M1 or M2")
        self.load_station(row["Station"])
        origin = index_of(row["Origin_Time"])
        start = index_of(row["Input_Start"])
        target = index_of(row["Target_Time"])
        horizon = int(row["Forecast_Horizon"])
        if not (0 <= start <= origin < target < N_TRAIN_VAL and origin - start == 23 and target - origin == horizon):
            raise RuntimeError("Invalid common index time relationship")
        if row["Input_End"] != row["Origin_Time"] or row["Kalman_24h_Complete"] != "True" or row["Raw_Target_Available"] != "True":
            raise RuntimeError("Invalid common-index eligibility flags")
        assert self.kalman is not None and self.raw is not None
        kal = self.kalman[start:origin + 1]
        if kal.shape != (24, 6) or not np.isfinite(kal).all() or not math.isfinite(self.raw[target]):
            raise RuntimeError("Common index no longer matches workbook values")
        x = ((kal - self.kal_mean) / self.kal_scale).astype(np.float32)
        target_param = self.manifest["scalers"]["target_by_horizon"][str(horizon)]
        y_scaled = np.array([(self.raw[target] - target_param["mean"]) / target_param["scale"]], dtype=np.float32)
        metadata = {"Station": row["Station"], "Origin_Time": row["Origin_Time"],
                    "Target_Time": row["Target_Time"], "Forecast_Horizon": horizon,
                    "Split": row["Split"], "Raw_Target_Original": float(self.raw[target])}
        return x, y_scaled, metadata


def inverse_target(y_scaled: np.ndarray, horizon: int, manifest: dict) -> np.ndarray:
    param = manifest["scalers"]["target_by_horizon"][str(horizon)]
    return np.asarray(y_scaled, dtype=np.float64) * param["scale"] + param["mean"]


@contextmanager
def workbook_readers() -> Iterator[dict]:
    books = {name: load_workbook(path, read_only=True, data_only=True)
             for name, path in SOURCES.items()}
    try:
        yield books
    finally:
        for book in books.values():
            book.close()

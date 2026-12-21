"""Shared, original-unit metrics for the 19-station 2x2 comparison."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np


KEY_FIELDS = ("Station", "Origin_Time", "Target_Time", "Horizon", "Seed")


def sample_key(row: Mapping) -> tuple:
    return tuple(row[name] for name in KEY_FIELDS)


def inverse_target(values: Sequence[float] | np.ndarray, scaler: Mapping) -> np.ndarray:
    """Restore Raw Chlorophyll-a units; never clip negative predictions."""
    scale, mean = float(scaler["scale"]), float(scaler["mean"])
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(mean):
        raise ValueError("Invalid target scaler")
    return np.asarray(values, dtype=np.float64) * scale + mean


def _one_group(truth: np.ndarray, prediction: np.ndarray) -> dict:
    if truth.size == 0:
        raise ValueError("Metric group cannot be empty")
    residual = prediction - truth
    square_error = np.square(residual)
    abs_error = np.abs(residual)
    ss_total = float(np.square(truth - np.mean(truth)).sum(dtype=np.float64))
    ss_residual = float(square_error.sum(dtype=np.float64))
    r2 = 1.0 - ss_residual / ss_total if truth.size >= 2 and ss_total > 0 else None
    return {
        "n": int(truth.size),
        "rmse": float(np.sqrt(np.mean(square_error, dtype=np.float64))),
        "mae": float(np.mean(abs_error, dtype=np.float64)),
        "r2": r2,
        "negative_prediction_count": int(np.count_nonzero(prediction < 0)),
        "negative_prediction_rate": float(np.mean(prediction < 0)),
    }


def calculate_metrics(
    records: Iterable[Mapping], expected_stations: Sequence[str], *,
    scaled_target: Mapping | None = None, require_all_stations: bool = True,
    check_sample_keys: bool = True,
) -> dict:
    """Compute station, macro, and pooled metrics from completed rows only.

    Records use ``Station``, ``y_true``, ``y_pred`` and, by default, all five
    KEY_FIELDS. ``scaled_target`` inverse-transforms BOTH truth and prediction
    before computing metrics. Undefined R² (n<2 or constant truth) is None.
    If a station is absent, the default is to fail closed; Stage 6 must lock
    the research policy before relaxing this rule.
    """
    if len(expected_stations) != 19 or len(set(expected_stations)) != 19:
        raise ValueError("Exactly 19 distinct expected stations are required")
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    seen: set[tuple] = set()
    for row in records:
        station = str(row["Station"])
        if station not in expected_stations:
            raise ValueError(f"Unexpected station: {station}")
        if check_sample_keys:
            key = sample_key(row)
            if key in seen:
                raise ValueError(f"Duplicate sample key: {key}")
            seen.add(key)
        true, pred = float(row["y_true"]), float(row["y_pred"])
        if scaled_target is not None:
            true, pred = inverse_target([true, pred], scaled_target).tolist()
        if not (math.isfinite(true) and math.isfinite(pred)):
            raise ValueError("Non-finite truth or prediction")
        grouped[station].append((true, pred))
    missing = [name for name in expected_stations if not grouped[name]]
    if require_all_stations and missing:
        raise ValueError(f"Missing station metrics; Stage 6 policy unresolved: {missing}")
    if not any(grouped.values()):
        raise ValueError("No completed predictions")
    by_station = {}
    all_truth, all_pred = [], []
    for station in expected_stations:
        if not grouped[station]:
            continue
        pair = np.asarray(grouped[station], dtype=np.float64)
        by_station[station] = _one_group(pair[:, 0], pair[:, 1])
        all_truth.extend(pair[:, 0])
        all_pred.extend(pair[:, 1])
    pooled = _one_group(np.asarray(all_truth, dtype=np.float64),
                        np.asarray(all_pred, dtype=np.float64))
    return {
        "by_station": by_station,
        "macro_rmse": float(np.mean([item["rmse"] for item in by_station.values()])),
        "macro_mae": float(np.mean([item["mae"] for item in by_station.values()])),
        "pooled": pooled,
        "station_count": len(by_station),
        "missing_stations": missing,
        "total_samples": pooled["n"],
        "unit": "mg/m³ Raw Chlorophyll-a",
        "negative_predictions_clipped": False,
    }

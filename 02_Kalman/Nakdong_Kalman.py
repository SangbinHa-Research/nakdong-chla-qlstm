#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Causal univariate Kalman imputation for Nakdong River hourly data.

The script reads the fixed Nakdong_Raw.xlsx workbook, fits 114 independent
Local Linear Trend models with TRAIN data only, and writes only gaps of at
most six consecutive hours. Long gaps remain blank and form filter segment
boundaries. Negative Kalman estimates are floored to zero only for EC, DO,
TOC, and Chl-a; raw observations are never floored. No smoother, future
observation, interpolation, or fallback imputation is used.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import platform
import sys
import traceback
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from importlib import metadata
from numbers import Real
from pathlib import Path
from typing import Any, Iterable


CODE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NAKDONG_DATA", CODE.parent / "Zenodo2")).resolve()
WORK = Path(os.environ.get("NAKDONG_OUT", CODE.parent / "runs" / "preparation")).resolve()
BASE_DIR = (WORK / "02_Kalman_Data").resolve()
INPUT_FILE = DATA / "01_Raw_Data/Nakdong_Raw.xlsx"
OUTPUT_FILE = BASE_DIR / "Nakdong_Kalman.xlsx"
PARAM_FILE = BASE_DIR / "Nakdong_Parameters.xlsx"
TEMP_OUTPUT_FILE = BASE_DIR / "Nakdong_Kalman.tmp.xlsx"
TEMP_PARAM_FILE = BASE_DIR / "Nakdong_Parameters.tmp.xlsx"

COMMON_START = datetime(2013, 11, 11, 12, 0, 0)
COMMON_END = datetime(2025, 12, 29, 11, 0, 0)
TRAIN_START = COMMON_START
TRAIN_END = datetime(2021, 12, 31, 23, 0, 0)
VALIDATION_START = datetime(2022, 1, 1, 0, 0, 0)
VALIDATION_END = datetime(2023, 12, 31, 23, 0, 0)
TEST_START = datetime(2024, 1, 1, 0, 0, 0)
TEST_END = COMMON_END
ONE_HOUR = timedelta(hours=1)

EXPECTED_STATIONS = 19
EXPECTED_VARIABLES = 6
EXPECTED_SERIES = EXPECTED_STATIONS * EXPECTED_VARIABLES
EXPECTED_ROWS = int((COMMON_END - COMMON_START) / ONE_HOUR) + 1
TRAIN_ROWS = int((TRAIN_END - TRAIN_START) / ONE_HOUR) + 1
MAX_IMPUTABLE_GAP_HOURS = 6
MIN_TRAIN_OBSERVED = 24

EXPECTED_HEADERS = (
    "Measurement DateTime",
    "Water Temperature (°C)",
    "pH (dimensionless)",
    "Electrical Conductivity (μS/cm)",
    "Dissolved Oxygen (mg/L)",
    "Total Organic Carbon (mg/L)",
    "Chlorophyll-a (mg/m³)",
)

# Apply the physical lower bound only to newly generated Kalman values for
# these variables. Raw observations, Water Temperature, pH, and long gaps
# never pass through this adjustment.
NONNEGATIVE_IMPUTED_VARIABLES = frozenset(
    {
        "Electrical Conductivity (μS/cm)",
        "Dissolved Oxygen (mg/L)",
        "Total Organic Carbon (mg/L)",
        "Chlorophyll-a (mg/m³)",
    }
)

REQUIRED_DEPENDENCIES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "statsmodels": "statsmodels",
    "openpyxl": "openpyxl",
    "xlsxwriter": "XlsxWriter",
}


@dataclass
class Dependencies:
    np: Any
    minimize: Any
    UnobservedComponents: Any
    load_workbook: Any
    xlsxwriter: Any


@dataclass
class Issue:
    severity: str
    station: str = "-"
    variable: str = "-"
    timestamp: Any = "-"
    issue_type: str = "UNSPECIFIED"
    observed_value: Any = "-"
    generated_value: Any = "-"
    message: str = ""


@dataclass(frozen=True)
class GapRun:
    start: int
    stop: int
    length: int


@dataclass
class PrecheckResult:
    sheet_names: tuple[str, ...] = ()
    headers: tuple[str, ...] = ()
    duplicate_timestamps: int = 0
    unexpected_tokens: int = 0
    issues: list[Issue] = field(default_factory=list)


class PipelineFailure(RuntimeError):
    """Raised when a critical scientific or structural QA condition fails."""


def load_dependencies() -> Dependencies | None:
    missing = [
        package
        for module_name, package in REQUIRED_DEPENDENCIES.items()
        if importlib.util.find_spec(module_name) is None
    ]
    if missing:
        for package in missing:
            print("MISSING DEPENDENCY:")
            print(package)
            print()
            print("INSTALL COMMAND:")
            print(f"python -m pip install {package}")
            print()
        return None

    np = importlib.import_module("numpy")
    scipy_optimize = importlib.import_module("scipy.optimize")
    structural = importlib.import_module(
        "statsmodels.tsa.statespace.structural"
    )
    openpyxl = importlib.import_module("openpyxl")
    xlsxwriter = importlib.import_module("xlsxwriter")
    return Dependencies(
        np=np,
        minimize=scipy_optimize.minimize,
        UnobservedComponents=structural.UnobservedComponents,
        load_workbook=openpyxl.load_workbook,
        xlsxwriter=xlsxwriter,
    )


def package_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def parse_datetime(value: Any, station: str, excel_row: int) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, str):
        text = value.strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
    raise PipelineFailure(
        f"{station}, Excel row {excel_row}: invalid datetime {value!r}"
    )


def is_blank(value: Any) -> bool:
    return value is None or (
        isinstance(value, float) and math.isnan(value)
    )


def numeric_value(value: Any) -> float | None:
    if is_blank(value):
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"non-numeric value {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise TypeError(f"non-finite numeric value {value!r}")
    return result


def add_issue(
    issues: list[Issue],
    severity: str,
    station: str,
    variable: str,
    timestamp: Any,
    issue_type: str,
    observed_value: Any,
    generated_value: Any,
    message: str,
) -> None:
    issues.append(
        Issue(
            severity=severity,
            station=station,
            variable=variable,
            timestamp=timestamp,
            issue_type=issue_type,
            observed_value=observed_value,
            generated_value=generated_value,
            message=message,
        )
    )


def precheck_input(deps: Dependencies) -> PrecheckResult:
    result = PrecheckResult()
    if not INPUT_FILE.exists() or INPUT_FILE.stat().st_size == 0:
        add_issue(
            result.issues, "CRITICAL", "-", "-", "-",
            "INPUT_FILE_MISSING", "-", "-",
            f"Input workbook not found: {INPUT_FILE}",
        )
        return result

    try:
        workbook = deps.load_workbook(
            INPUT_FILE, read_only=True, data_only=False
        )
    except Exception as exc:
        add_issue(
            result.issues, "CRITICAL", "-", "-", "-",
            "INPUT_WORKBOOK_OPEN_FAILURE", "-", "-", repr(exc),
        )
        return result

    try:
        result.sheet_names = tuple(workbook.sheetnames)
        if len(result.sheet_names) != EXPECTED_STATIONS:
            add_issue(
                result.issues, "CRITICAL", "-", "-", "-",
                "STATION_COUNT_MISMATCH", EXPECTED_STATIONS,
                len(result.sheet_names),
                "Input workbook must contain exactly 19 station sheets.",
            )

        for sheet_index, station in enumerate(result.sheet_names, start=1):
            worksheet = workbook[station]
            if worksheet.max_column != len(EXPECTED_HEADERS):
                add_issue(
                    result.issues, "CRITICAL", station, "-", "-",
                    "COLUMN_COUNT_MISMATCH", len(EXPECTED_HEADERS),
                    worksheet.max_column,
                    "Expected one datetime and six measurement columns.",
                )

            rows = worksheet.iter_rows(values_only=True)
            try:
                headers = tuple(next(rows))
            except StopIteration:
                add_issue(
                    result.issues, "CRITICAL", station, "-", "-",
                    "EMPTY_SHEET", "-", "-", "Worksheet is empty.",
                )
                continue

            if not result.headers:
                result.headers = headers
            if headers != EXPECTED_HEADERS:
                add_issue(
                    result.issues, "CRITICAL", station, "-", "-",
                    "HEADER_MISMATCH", repr(EXPECTED_HEADERS), repr(headers),
                    "Column names or order differ from the verified raw workbook.",
                )

            row_count = 0
            previous_time: datetime | None = None
            for excel_row, row in enumerate(rows, start=2):
                row_count += 1
                try:
                    measured_at = parse_datetime(row[0], station, excel_row)
                except Exception as exc:
                    add_issue(
                        result.issues, "CRITICAL", station,
                        EXPECTED_HEADERS[0], "-", "DATETIME_PARSE_ERROR",
                        row[0], "-", str(exc),
                    )
                    continue

                expected_time = COMMON_START + (row_count - 1) * ONE_HOUR
                if previous_time is not None and measured_at == previous_time:
                    result.duplicate_timestamps += 1
                    add_issue(
                        result.issues, "CRITICAL", station,
                        EXPECTED_HEADERS[0], measured_at,
                        "DUPLICATE_TIMESTAMP", measured_at, "-",
                        "Duplicate timestamps are not automatically resolved.",
                    )
                if measured_at != expected_time:
                    add_issue(
                        result.issues, "CRITICAL", station,
                        EXPECTED_HEADERS[0], measured_at,
                        "HOURLY_TIMELINE_ERROR", expected_time, measured_at,
                        "Timestamp does not match the exact hourly grid.",
                    )
                previous_time = measured_at

                for column_index, header in enumerate(
                    EXPECTED_HEADERS[1:], start=1
                ):
                    value = row[column_index]
                    try:
                        numeric_value(value)
                    except TypeError as exc:
                        result.unexpected_tokens += 1
                        add_issue(
                            result.issues, "CRITICAL", station, header,
                            measured_at, "UNEXPECTED_NON_NUMERIC_TOKEN",
                            value, "-", str(exc),
                        )

            if row_count != EXPECTED_ROWS:
                add_issue(
                    result.issues, "CRITICAL", station, "-", "-",
                    "ROW_COUNT_MISMATCH", EXPECTED_ROWS, row_count,
                    "Station must contain the complete common hourly grid.",
                )
            print(
                f"PRECHECK [{sheet_index:02d}/{len(result.sheet_names):02d}] "
                f"{station} | rows={row_count:,}"
            )
    finally:
        workbook.close()

    return result


def read_station_sheet(
    worksheet: Any,
    deps: Dependencies,
) -> tuple[list[datetime], Any]:
    rows = worksheet.iter_rows(values_only=True)
    headers = tuple(next(rows))
    if headers != EXPECTED_HEADERS:
        raise PipelineFailure(f"{worksheet.title}: headers changed after precheck")

    timestamps: list[datetime] = []
    values = deps.np.full(
        (EXPECTED_ROWS, EXPECTED_VARIABLES), deps.np.nan, dtype=float
    )
    for output_row, row in enumerate(rows):
        if output_row >= EXPECTED_ROWS:
            raise PipelineFailure(f"{worksheet.title}: too many data rows")
        measured_at = parse_datetime(row[0], worksheet.title, output_row + 2)
        expected_time = COMMON_START + output_row * ONE_HOUR
        if measured_at != expected_time:
            raise PipelineFailure(
                f"{worksheet.title}: expected {expected_time}, got {measured_at}"
            )
        timestamps.append(measured_at)
        for column_index, value in enumerate(row[1:]):
            parsed = numeric_value(value)
            if parsed is not None:
                values[output_row, column_index] = parsed

    if len(timestamps) != EXPECTED_ROWS:
        raise PipelineFailure(
            f"{worksheet.title}: read {len(timestamps):,} rows; "
            f"expected {EXPECTED_ROWS:,}"
        )
    return timestamps, values


def find_gap_runs(missing_mask: Any) -> list[GapRun]:
    runs: list[GapRun] = []
    index = 0
    size = int(missing_mask.size)
    while index < size:
        if not bool(missing_mask[index]):
            index += 1
            continue
        start = index
        while index < size and bool(missing_mask[index]):
            index += 1
        runs.append(GapRun(start=start, stop=index, length=index - start))
    return runs


def contiguous_true_segments(mask: Any) -> Iterable[tuple[int, int]]:
    index = 0
    size = int(mask.size)
    while index < size:
        while index < size and not bool(mask[index]):
            index += 1
        if index >= size:
            break
        start = index
        while index < size and bool(mask[index]):
            index += 1
        yield start, index


def array_text(array: Any, deps: Dependencies) -> str:
    return deps.np.array2string(
        deps.np.asarray(array),
        precision=17,
        separator=", ",
        suppress_small=False,
        max_line_width=1_000_000,
    )


def fit_training_model(
    full_series: Any,
    station: str,
    variable: str,
    deps: Dependencies,
    issues: list[Issue],
) -> dict[str, Any]:
    np = deps.np
    train_series = full_series[:TRAIN_ROWS]
    observed_mask = ~np.isnan(train_series)
    observed = train_series[observed_mask]
    observed_count = int(observed.size)
    missing_count = int(TRAIN_ROWS - observed_count)

    if observed_count < MIN_TRAIN_OBSERVED:
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "INSUFFICIENT_TRAINING_OBSERVATIONS", observed_count, "-",
            f"At least {MIN_TRAIN_OBSERVED} TRAIN observations are required.",
        )
        raise PipelineFailure(
            f"{station} / {variable}: insufficient TRAIN observations"
        )

    training_mean = float(np.mean(observed))
    training_std = float(np.std(observed, ddof=0))
    if not math.isfinite(training_mean) or not math.isfinite(training_std):
        raise PipelineFailure(
            f"{station} / {variable}: non-finite TRAIN mean or std"
        )
    if training_std <= 0.0:
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "ZERO_TRAINING_STD", training_std, "-",
            "Local Linear Trend fitting requires non-constant TRAIN data.",
        )
        raise PipelineFailure(f"{station} / {variable}: zero TRAIN std")

    train_z = (train_series - training_mean) / training_std
    captured_warnings: list[str] = []

    try:
        with warnings.catch_warnings(record=True) as warning_records:
            warnings.simplefilter("once")
            model = deps.UnobservedComponents(
                train_z,
                level="local linear trend",
            )
            start_transformed = np.asarray(model.start_params, dtype=float)
            start_unconstrained = np.asarray(
                model.untransform_params(start_transformed), dtype=float
            )

            def objective(unconstrained: Any) -> float:
                transformed = model.transform_params(unconstrained)
                loglike = float(model.loglike(transformed, transformed=True))
                if not math.isfinite(loglike):
                    return 1.0e100
                return -loglike

            optimization = deps.minimize(
                objective,
                start_unconstrained,
                method="L-BFGS-B",
                options={
                    "maxiter": 500,
                    "ftol": 1.0e-12,
                    "gtol": 1.0e-8,
                    "maxls": 50,
                },
            )
            params = np.asarray(
                model.transform_params(optimization.x), dtype=float
            )
            # filter() is intentionally used instead of any smoother method.
            fitted_filter = model.filter(params, transformed=True)
            captured_warnings = [
                f"{type(item.message).__name__}: {item.message}"
                for item in warning_records
            ]
    except Exception as exc:
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "KALMAN_FIT_EXCEPTION", "-", "-", repr(exc),
        )
        raise PipelineFailure(
            f"{station} / {variable}: Kalman fit exception: {exc}"
        ) from exc

    for warning_message in captured_warnings:
        add_issue(
            issues, "WARNING", station, variable, "-",
            "FIT_OR_NUMERICAL_WARNING", "-", "-", warning_message,
        )

    if not bool(optimization.success):
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "FIT_CONVERGENCE_FAILURE", "-", "-",
            f"L-BFGS-B status={optimization.status}: {optimization.message}",
        )
        raise PipelineFailure(
            f"{station} / {variable}: optimization did not converge"
        )

    param_names = tuple(model.param_names)
    if len(param_names) != len(params) or not bool(np.all(np.isfinite(params))):
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "PARAMETER_EXTRACTION_FAILURE", repr(param_names),
            array_text(params, deps),
            "Parameter names/values are incomplete or non-finite.",
        )
        raise PipelineFailure(
            f"{station} / {variable}: parameter extraction failure"
        )

    initialization = getattr(model.ssm, "initialization", None)
    initialization_type = getattr(
        initialization, "initialization_type", type(initialization).__name__
    )
    filter_results = fitted_filter.filter_results
    parameter_values = {
        name: float(value) for name, value in zip(param_names, params)
    }

    return {
        "training_observed_count": observed_count,
        "training_missing_count": missing_count,
        "training_mean": training_mean,
        "training_std": training_std,
        "params": params,
        "parameter_values": parameter_values,
        "state_dimension": int(model.k_states),
        "fit_converged": True,
        "optimization_status": int(optimization.status),
        "optimization_message": str(optimization.message),
        "optimization_iterations": int(getattr(optimization, "nit", -1)),
        "optimization_evaluations": int(getattr(optimization, "nfev", -1)),
        "log_likelihood": float(fitted_filter.llf),
        "aic": float(fitted_filter.aic),
        "bic": float(fitted_filter.bic),
        "initialization_type": str(initialization_type),
        "initial_state": array_text(filter_results.initial_state, deps),
        "initial_state_covariance": array_text(
            filter_results.initial_state_cov, deps
        ),
        "fit_warnings": " | ".join(captured_warnings),
    }


def filter_and_impute(
    raw_series: Any,
    timestamps: list[datetime],
    fit: dict[str, Any],
    station: str,
    variable: str,
    deps: Dependencies,
    issues: list[Issue],
) -> tuple[Any, dict[str, Any]]:
    np = deps.np
    missing_mask = np.isnan(raw_series)
    observed_mask = ~missing_mask
    runs = find_gap_runs(missing_mask)
    short_mask = np.zeros(raw_series.size, dtype=bool)
    long_mask = np.zeros(raw_series.size, dtype=bool)
    run_counts = {length: 0 for length in range(1, 7)}
    imputed_by_length = {length: 0 for length in range(1, 7)}
    long_run_count = 0

    for run in runs:
        if run.length <= MAX_IMPUTABLE_GAP_HOURS:
            short_mask[run.start:run.stop] = True
            run_counts[run.length] += 1
        else:
            long_mask[run.start:run.stop] = True
            long_run_count += 1

    output = raw_series.copy()
    lower_bound_adjusted_mask = np.zeros(raw_series.size, dtype=bool)
    usable_mask = ~long_mask
    for segment_start, segment_stop in contiguous_true_segments(usable_mask):
        segment_short = short_mask[segment_start:segment_stop]
        if not bool(np.any(segment_short)):
            continue

        segment = raw_series[segment_start:segment_stop]
        segment_z = (
            segment - fit["training_mean"]
        ) / fit["training_std"]
        try:
            with warnings.catch_warnings(record=True) as warning_records:
                warnings.simplefilter("once")
                segment_model = deps.UnobservedComponents(
                    segment_z,
                    level="local linear trend",
                )
                filtered = segment_model.filter(
                    fit["params"], transformed=True
                )
                forecasts_z = np.asarray(
                    filtered.filter_results.forecasts[0], dtype=float
                )
            for item in warning_records:
                add_issue(
                    issues, "WARNING", station, variable,
                    timestamps[segment_start], "FILTER_NUMERICAL_WARNING",
                    "-", "-", f"{type(item.message).__name__}: {item.message}",
                )
        except Exception as exc:
            add_issue(
                issues, "CRITICAL", station, variable,
                timestamps[segment_start], "CAUSAL_FILTER_FAILURE",
                "-", "-", repr(exc),
            )
            raise PipelineFailure(
                f"{station} / {variable}: causal filter failure"
            ) from exc

        local_positions = np.flatnonzero(segment_short)
        generated = (
            forecasts_z[local_positions] * fit["training_std"]
            + fit["training_mean"]
        )
        global_positions = segment_start + local_positions

        # Validate before flooring so that -Inf is never hidden as a valid 0.
        nonfinite_generated = ~np.isfinite(generated)
        if bool(np.any(nonfinite_generated)):
            first_local = int(np.flatnonzero(nonfinite_generated)[0])
            first_global = int(global_positions[first_local])
            add_issue(
                issues, "CRITICAL", station, variable,
                timestamps[first_global], "NONFINITE_KALMAN_ESTIMATE",
                "blank", float(generated[first_local]),
                "A non-finite Kalman estimate was generated before physical "
                "lower-bound processing.",
            )
            raise PipelineFailure(
                f"{station} / {variable}: non-finite Kalman estimate"
            )

        if variable in NONNEGATIVE_IMPUTED_VARIABLES:
            negative_local_mask = generated < 0.0
            if bool(np.any(negative_local_mask)):
                negative_local_indices = np.flatnonzero(negative_local_mask)
                negative_global_positions = global_positions[
                    negative_local_indices
                ]
                original_estimates = generated[negative_local_indices].copy()
                generated = generated.copy()
                generated[negative_local_indices] = 0.0
                lower_bound_adjusted_mask[negative_global_positions] = True

                for global_position, original_estimate in zip(
                    negative_global_positions, original_estimates
                ):
                    add_issue(
                        issues,
                        "INFO",
                        station,
                        variable,
                        timestamps[int(global_position)],
                        "IMPUTED_NEGATIVE_FLOORED_TO_ZERO",
                        "blank",
                        0.0,
                        "Kalman estimate "
                        f"{float(original_estimate):.17g} was below zero; "
                        "the final imputed output was stored as 0. Raw "
                        "observations were not modified.",
                    )

        output[global_positions] = generated

    for run in runs:
        if run.length <= MAX_IMPUTABLE_GAP_HOURS:
            count = int(np.count_nonzero(np.isfinite(output[run.start:run.stop])))
            imputed_by_length[run.length] += count

    observed_changed = int(
        np.count_nonzero(output[observed_mask] != raw_series[observed_mask])
    )
    long_gap_imputed = int(np.count_nonzero(np.isfinite(output[long_mask])))
    short_failed = int(np.count_nonzero(np.isnan(output[short_mask])))
    positive_inf = int(np.count_nonzero(np.isposinf(output)))
    negative_inf = int(np.count_nonzero(np.isneginf(output)))

    if observed_changed:
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "OBSERVED_VALUE_MODIFICATION", observed_changed, "-",
            "One or more raw observed values changed.",
        )
    if long_gap_imputed:
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "LONG_GAP_IMPUTATION", long_gap_imputed, "-",
            "One or more cells in a >6 h gap were imputed.",
        )
    if short_failed:
        first_index = int(np.flatnonzero(short_mask & np.isnan(output))[0])
        add_issue(
            issues, "CRITICAL", station, variable, timestamps[first_index],
            "SHORT_GAP_IMPUTATION_FAILURE", "NaN", "NaN",
            f"{short_failed} short-gap cells were not imputed.",
        )
    if positive_inf or negative_inf:
        add_issue(
            issues, "CRITICAL", station, variable, "-",
            "INFINITE_KALMAN_OUTPUT", "-",
            f"+Inf={positive_inf}, -Inf={negative_inf}",
            "Kalman output must be finite.",
        )

    remaining_missing = int(np.count_nonzero(np.isnan(output)))
    if remaining_missing:
        first_remaining = int(np.flatnonzero(np.isnan(output))[0])
        add_issue(
            issues, "INFO", station, variable, timestamps[first_remaining],
            "EXPECTED_LONG_GAP_NAN", "NaN", "NaN",
            f"{remaining_missing} cells in >6 h gaps remain blank as required.",
        )

    observed_values = raw_series[observed_mask]
    imputed_values = output[short_mask & np.isfinite(output)]
    unfloored_imputed_values = output[
        short_mask & np.isfinite(output) & ~lower_bound_adjusted_mask
    ]
    observed_min = float(np.min(observed_values))
    observed_max = float(np.max(observed_values))
    imputed_min = (
        float(np.min(imputed_values)) if imputed_values.size else None
    )
    imputed_max = (
        float(np.max(imputed_values)) if imputed_values.size else None
    )
    if unfloored_imputed_values.size:
        unfloored_min = float(np.min(unfloored_imputed_values))
        unfloored_max = float(np.max(unfloored_imputed_values))
        unusual_mask = (unfloored_imputed_values < observed_min) | (
            unfloored_imputed_values > observed_max
        )
        unusual_count = int(np.count_nonzero(unusual_mask))
        if unusual_count:
            add_issue(
                issues, "WARNING", station, variable, "-",
                "IMPUTED_VALUE_OUTSIDE_OBSERVED_RANGE",
                f"[{observed_min!r}, {observed_max!r}]",
                f"[{unfloored_min!r}, {unfloored_max!r}]",
                f"{unusual_count} generated values are outside the raw "
                "observed range; no additional clipping was applied.",
            )

    total_imputed = int(np.count_nonzero(short_mask & np.isfinite(output)))
    summary = {
        "Station": station,
        "Variable": variable,
        "Raw Observed Cells": int(np.count_nonzero(observed_mask)),
        "Raw Missing Cells": int(np.count_nonzero(missing_mask)),
        **{f"Gap_{length}h_Runs": run_counts[length] for length in range(1, 7)},
        "Gap_GT6h_Runs": long_run_count,
        **{
            f"Imputed_{length}h_Cells": imputed_by_length[length]
            for length in range(1, 7)
        },
        "Total Imputed Cells": total_imputed,
        "Remaining Missing Cells": remaining_missing,
        "Observed Cells Changed": observed_changed,
        "Lower Bound Adjusted Cells": int(
            np.count_nonzero(lower_bound_adjusted_mask)
        ),
        "Raw Observed Cells Floored": int(
            np.count_nonzero(lower_bound_adjusted_mask & observed_mask)
        ),
        "Long Gap Imputed Cells": long_gap_imputed,
        "Short Gap Failed Cells": short_failed,
        "Positive Inf Output Count": positive_inf,
        "Negative Inf Output Count": negative_inf,
        "Observed Min": observed_min,
        "Observed Max": observed_max,
        "Imputed Min": imputed_min,
        "Imputed Max": imputed_max,
        "Status": (
            "PASS"
            if not any(
                (observed_changed, long_gap_imputed, short_failed,
                 positive_inf, negative_inf)
            )
            else "FAIL"
        ),
    }
    return output, summary


def write_station_output(
    workbook: Any,
    station: str,
    headers: tuple[str, ...],
    timestamps: list[datetime],
    values: Any,
    header_format: Any,
    date_format: Any,
) -> None:
    worksheet = workbook.add_worksheet(station)
    for column_index, header in enumerate(headers):
        worksheet.write(0, column_index, header, header_format)
    worksheet.freeze_panes(1, 1)
    worksheet.set_column(0, 0, 22)
    worksheet.set_column(1, 1, 24)
    worksheet.set_column(2, 6, 31)

    for row_index, measured_at in enumerate(timestamps, start=1):
        worksheet.write_datetime(row_index, 0, measured_at, date_format)
        for column_index in range(EXPECTED_VARIABLES):
            value = float(values[row_index - 1, column_index])
            if math.isnan(value):
                worksheet.write_blank(row_index, column_index + 1, None)
            elif math.isfinite(value):
                worksheet.write_number(row_index, column_index + 1, value)
            else:
                raise PipelineFailure(
                    f"{station}: non-finite output at row {row_index + 1}, "
                    f"column {column_index + 2}"
                )
    worksheet.autofilter(0, 0, EXPECTED_ROWS, len(headers) - 1)


def process_workbook(
    deps: Dependencies,
    precheck: PrecheckResult,
    issues: list[Issue],
    parameter_records: list[dict[str, Any]],
    gap_records: list[dict[str, Any]],
) -> None:
    source = deps.load_workbook(INPUT_FILE, read_only=True, data_only=False)

    try:
        with deps.xlsxwriter.Workbook(
            TEMP_OUTPUT_FILE,
            {"constant_memory": True, "strings_to_numbers": False},
        ) as target:
            target.set_properties(
                {
                    "title": "Nakdong River Causal Kalman Data",
                    "subject": "Short-gap causal univariate Kalman imputation",
                    "author": "NakdongFFT research workflow",
                    "comments": (
                        "Local Linear Trend; TRAIN-only parameters; no smoother; "
                        "gaps longer than six hours remain blank."
                    ),
                }
            )
            header_format = target.add_format(
                {
                    "bold": True,
                    "align": "center",
                    "valign": "vcenter",
                    "bg_color": "#D9EAF7",
                    "border": 1,
                }
            )
            date_format = target.add_format(
                {"num_format": "yyyy-mm-dd hh:mm:ss"}
            )

            for station_index, station in enumerate(
                precheck.sheet_names, start=1
            ):
                print(f"[{station_index:02d}/{EXPECTED_STATIONS:02d}] {station}")
                timestamps, raw_values = read_station_sheet(
                    source[station], deps
                )
                output_values = raw_values.copy()

                for variable_index, variable in enumerate(
                    precheck.headers[1:]
                ):
                    raw_series = raw_values[:, variable_index]
                    fit = fit_training_model(
                        raw_series, station, variable, deps, issues
                    )
                    processed, gap_summary = filter_and_impute(
                        raw_series,
                        timestamps,
                        fit,
                        station,
                        variable,
                        deps,
                        issues,
                    )
                    output_values[:, variable_index] = processed
                    gap_records.append(gap_summary)

                    parameter_records.append(
                        {
                            "Station": station,
                            "Variable": variable,
                            "Training Start": TRAIN_START,
                            "Training End": TRAIN_END,
                            "Training Total Rows": TRAIN_ROWS,
                            "Training Observed Count": fit[
                                "training_observed_count"
                            ],
                            "Training Missing Count": fit[
                                "training_missing_count"
                            ],
                            "Training Mean": fit["training_mean"],
                            "Training Std": fit["training_std"],
                            "Kalman Model": "Local Linear Trend",
                            "State Dimension": fit["state_dimension"],
                            "Fit Method": (
                                "Maximum Likelihood using Kalman filter "
                                "log-likelihood"
                            ),
                            "Optimization Method": "L-BFGS-B",
                            "Fit Converged": fit["fit_converged"],
                            "Optimization Status": fit[
                                "optimization_status"
                            ],
                            "Optimization Message": fit[
                                "optimization_message"
                            ],
                            "Optimization Iterations": fit[
                                "optimization_iterations"
                            ],
                            "Optimization Evaluations": fit[
                                "optimization_evaluations"
                            ],
                            "Log Likelihood": fit["log_likelihood"],
                            "AIC": fit["aic"],
                            "BIC": fit["bic"],
                            "Initial State Method": fit[
                                "initialization_type"
                            ],
                            "Initial State Values": fit["initial_state"],
                            "Initial State Covariance Summary": fit[
                                "initial_state_covariance"
                            ],
                            "Fit Warnings": fit["fit_warnings"],
                            "Observed Min": gap_summary["Observed Min"],
                            "Observed Max": gap_summary["Observed Max"],
                            "Imputed Min": gap_summary["Imputed Min"],
                            "Imputed Max": gap_summary["Imputed Max"],
                            "Status": gap_summary["Status"],
                            "parameter_values": fit["parameter_values"],
                        }
                    )

                    print(
                        f"    {variable} ... {gap_summary['Status']} | "
                        f"TRAIN observed={fit['training_observed_count']:,} | "
                        f"raw missing={gap_summary['Raw Missing Cells']:,} | "
                        f"imputed={gap_summary['Total Imputed Cells']:,} | "
                        f"floored={gap_summary['Lower Bound Adjusted Cells']:,} | "
                        f"remaining={gap_summary['Remaining Missing Cells']:,}"
                    )

                write_station_output(
                    target,
                    station,
                    precheck.headers,
                    timestamps,
                    output_values,
                    header_format,
                    date_format,
                )
    finally:
        source.close()

def write_table(
    workbook: Any,
    sheet_name: str,
    headers: list[str],
    records: list[dict[str, Any]],
    header_format: Any,
    date_format: Any,
    precision_format: Any,
) -> None:
    worksheet = workbook.add_worksheet(sheet_name)
    for column, header in enumerate(headers):
        worksheet.write(0, column, header, header_format)
    worksheet.freeze_panes(1, 0)
    worksheet.set_column(0, max(0, len(headers) - 1), 20)
    for row, record in enumerate(records, start=1):
        for column, header in enumerate(headers):
            value = record.get(header)
            if value is None:
                worksheet.write_blank(row, column, None)
            elif isinstance(value, datetime):
                worksheet.write_datetime(row, column, value, date_format)
            elif isinstance(value, bool):
                worksheet.write_boolean(row, column, value)
            elif isinstance(value, Real) and math.isfinite(float(value)):
                fmt = precision_format if (
                    header.startswith("sigma2.")
                    or header in {
                        "Training Mean", "Training Std", "Log Likelihood",
                        "AIC", "BIC", "Observed Min", "Observed Max",
                        "Imputed Min", "Imputed Max",
                    }
                ) else None
                worksheet.write_number(row, column, float(value), fmt)
            else:
                worksheet.write_string(row, column, str(value)[:32767])
    if records:
        worksheet.autofilter(0, 0, len(records), len(headers) - 1)


def build_qa_records(
    precheck: PrecheckResult,
    parameter_records: list[dict[str, Any]],
    gap_records: list[dict[str, Any]],
    issues: list[Issue],
    overall_status: str,
) -> list[dict[str, Any]]:
    def total(field: str) -> int:
        return sum(int(record.get(field, 0)) for record in gap_records)

    fit_failures = sum(
        1 for issue in issues if issue.issue_type in {
            "KALMAN_FIT_EXCEPTION",
            "FIT_CONVERGENCE_FAILURE",
            "PARAMETER_EXTRACTION_FAILURE",
            "INSUFFICIENT_TRAINING_OBSERVATIONS",
            "ZERO_TRAINING_STD",
        }
    )
    rows = [
        ("Station Count", EXPECTED_STATIONS, len(precheck.sheet_names)),
        ("Variable Count per Station", EXPECTED_VARIABLES,
         len(precheck.headers) - 1 if precheck.headers else 0),
        ("Independent Kalman Series", EXPECTED_SERIES,
         len(parameter_records)),
        ("Parameter Records", EXPECTED_SERIES, len(parameter_records)),
        ("Expected Rows per Station", EXPECTED_ROWS, EXPECTED_ROWS),
        ("Duplicate Timestamp Count", 0, precheck.duplicate_timestamps),
        ("Unexpected Non-Numeric Token Count", 0,
         precheck.unexpected_tokens),
        ("Raw Observed Values Changed", 0,
         total("Observed Cells Changed")),
        ("Raw Observed Cells Floored", 0,
         total("Raw Observed Cells Floored")),
        ("Long Gap >6 h Imputed Cells", 0,
         total("Long Gap Imputed Cells")),
        ("Short Gap <=6 h Failed Imputation Cells", 0,
         total("Short Gap Failed Cells")),
        ("Kalman Fit Failure Count", 0, fit_failures),
        ("Kalman Smoother Used", False, False),
        ("Future Observation Used", False, False),
        ("Validation Parameter Refitting", False, False),
        ("Test Parameter Refitting", False, False),
        ("NaN generated inside completed short gaps", 0,
         total("Short Gap Failed Cells")),
        ("Inf Output Count", 0, total("Positive Inf Output Count")),
        ("Negative Inf Output Count", 0,
         total("Negative Inf Output Count")),
        ("Raw Missing Cells", "informational", total("Raw Missing Cells")),
        ("Total Imputed Cells", "informational",
         total("Total Imputed Cells")),
        ("Negative Kalman Estimates Floored to Zero", "informational",
         total("Lower Bound Adjusted Cells")),
        ("Remaining Missing Cells", "informational",
         total("Remaining Missing Cells")),
    ]
    records = []
    for check, expected, actual in rows:
        status = "INFO" if expected == "informational" else (
            "PASS" if expected == actual else "FAIL"
        )
        records.append(
            {"Check": check, "Expected": expected, "Actual": actual,
             "Status": status}
        )
    records.append(
        {
            "Check": "Overall Status",
            "Expected": "PASS",
            "Actual": overall_status,
            "Status": overall_status,
        }
    )
    return records


def config_records(execution_time: datetime) -> list[dict[str, Any]]:
    values = [
        ("Study", "Nakdong River"),
        ("Base Directory", BASE_DIR.name),
        ("Input File", INPUT_FILE.name),
        ("Output File", OUTPUT_FILE.name),
        ("Parameter File", PARAM_FILE.name),
        ("Common Start", COMMON_START),
        ("Common End", COMMON_END),
        ("Training Start", TRAIN_START),
        ("Training End", TRAIN_END),
        ("Validation Start", VALIDATION_START),
        ("Validation End", VALIDATION_END),
        ("Test Start", TEST_START),
        ("Test End", TEST_END),
        ("Sampling Interval", "1 hour"),
        ("Maximum Imputed Gap", "6 hours"),
        ("Model Type", "Causal Univariate Kalman Filter"),
        ("State-Space Model", "Local Linear Trend (level + slope)"),
        ("Parameter Fitting", "Training only"),
        ("Standardization", "Training observed mean/std only"),
        ("Validation Refitting", False),
        ("Test Refitting", False),
        ("Kalman Smoother", False),
        ("Future Observation Used", False),
        ("Long Gap Imputation", False),
        ("Long Gap State Rule", "Segment boundary; filter reinitialized"),
        ("Observed Values Modified", False),
        ("Imputed Lower Bound", 0.0),
        (
            "Nonnegative Imputed Variables",
            "Electrical Conductivity; Dissolved Oxygen; "
            "Total Organic Carbon; Chlorophyll-a",
        ),
        (
            "Lower Bound Scope",
            "Kalman-generated short-gap values only; raw observations unchanged",
        ),
        ("Future Chl-a Target Rule", "Raw observed values only"),
        ("Minimum Training Observations", MIN_TRAIN_OBSERVED),
        ("Python version", platform.python_version()),
        ("numpy version", package_version("numpy")),
        ("scipy version", package_version("scipy")),
        ("statsmodels version", package_version("statsmodels")),
        ("pandas version", package_version("pandas")),
        ("openpyxl version", package_version("openpyxl")),
        ("XlsxWriter version", package_version("XlsxWriter")),
        ("Execution datetime", execution_time),
    ]
    return [{"Setting": key, "Value": value} for key, value in values]


def write_parameter_workbook(
    deps: Dependencies,
    precheck: PrecheckResult,
    parameter_records: list[dict[str, Any]],
    gap_records: list[dict[str, Any]],
    issues: list[Issue],
    overall_status: str,
    output_path: Path,
    execution_time: datetime,
) -> None:
    parameter_names: list[str] = []
    for record in parameter_records:
        for name in record.get("parameter_values", {}):
            if name not in parameter_names:
                parameter_names.append(name)
        for name, value in record.get("parameter_values", {}).items():
            record[name] = value

    parameter_headers = [
        "Station", "Variable", "Training Start", "Training End",
        "Training Total Rows", "Training Observed Count",
        "Training Missing Count", "Training Mean", "Training Std",
        "Kalman Model", "State Dimension", "Fit Method",
        "Optimization Method", "Fit Converged", "Optimization Status",
        "Optimization Message", "Optimization Iterations",
        "Optimization Evaluations", "Log Likelihood", "AIC", "BIC",
        *parameter_names,
        "Initial State Method", "Initial State Values",
        "Initial State Covariance Summary", "Fit Warnings",
        "Observed Min", "Observed Max", "Imputed Min", "Imputed Max",
        "Status",
    ]
    gap_headers = [
        "Station", "Variable", "Raw Observed Cells", "Raw Missing Cells",
        "Gap_1h_Runs", "Gap_2h_Runs", "Gap_3h_Runs", "Gap_4h_Runs",
        "Gap_5h_Runs", "Gap_6h_Runs", "Gap_GT6h_Runs",
        "Imputed_1h_Cells", "Imputed_2h_Cells", "Imputed_3h_Cells",
        "Imputed_4h_Cells", "Imputed_5h_Cells", "Imputed_6h_Cells",
        "Total Imputed Cells", "Remaining Missing Cells",
        "Observed Cells Changed", "Lower Bound Adjusted Cells",
        "Raw Observed Cells Floored", "Long Gap Imputed Cells",
        "Short Gap Failed Cells", "Positive Inf Output Count",
        "Negative Inf Output Count", "Observed Min", "Observed Max",
        "Imputed Min", "Imputed Max", "Status",
    ]
    qa_records = build_qa_records(
        precheck, parameter_records, gap_records, issues, overall_status
    )
    issue_records = [
        {
            "Severity": issue.severity,
            "Station": issue.station,
            "Variable": issue.variable,
            "Timestamp": issue.timestamp,
            "Issue_Type": issue.issue_type,
            "Observed_Value": issue.observed_value,
            "Generated_Value": issue.generated_value,
            "Message": issue.message,
        }
        for issue in issues
    ]
    if not any(issue.severity == "CRITICAL" for issue in issues):
        issue_records.append(
            {
                "Severity": "INFO", "Station": "-", "Variable": "-",
                "Timestamp": "-", "Issue_Type": "NO_CRITICAL_ISSUES",
                "Observed_Value": "-", "Generated_Value": "-",
                "Message": "No critical issues detected",
            }
        )

    with deps.xlsxwriter.Workbook(output_path) as workbook:
        workbook.set_properties(
            {
                "title": "Nakdong Kalman Parameters and QA",
                "subject": "Reproducibility record for Nakdong_Kalman.xlsx",
                "author": "NakdongFFT research workflow",
            }
        )
        header_format = workbook.add_format(
            {
                "bold": True, "align": "center", "valign": "vcenter",
                "bg_color": "#D9EAF7", "border": 1,
            }
        )
        date_format = workbook.add_format(
            {"num_format": "yyyy-mm-dd hh:mm:ss"}
        )
        precision_format = workbook.add_format(
            {"num_format": "0.000000000000000E+00"}
        )
        write_table(
            workbook, "Config", ["Setting", "Value"],
            config_records(execution_time), header_format, date_format,
            precision_format,
        )
        write_table(
            workbook, "Parameters", parameter_headers, parameter_records,
            header_format, date_format, precision_format,
        )
        write_table(
            workbook, "Gap_Summary", gap_headers, gap_records,
            header_format, date_format, precision_format,
        )
        write_table(
            workbook, "QA_Summary", ["Check", "Expected", "Actual", "Status"],
            qa_records, header_format, date_format, precision_format,
        )
        write_table(
            workbook, "Issues",
            ["Severity", "Station", "Variable", "Timestamp", "Issue_Type",
             "Observed_Value", "Generated_Value", "Message"],
            issue_records, header_format, date_format, precision_format,
        )


def has_critical_issues(issues: list[Issue]) -> bool:
    return any(issue.severity == "CRITICAL" for issue in issues)


def cleanup_temporary_files() -> None:
    for path in (TEMP_OUTPUT_FILE, TEMP_PARAM_FILE):
        if path.exists():
            path.unlink()


def print_failure(prefix: str, issues: list[Issue]) -> None:
    print()
    print(prefix)
    for issue in issues:
        if issue.severity == "CRITICAL":
            print(
                f"[{issue.severity}] {issue.station} / {issue.variable} | "
                f"{issue.issue_type} | {issue.message}"
            )


def print_success_summary(
    gap_records: list[dict[str, Any]],
    parameter_records: list[dict[str, Any]],
) -> None:
    raw_missing = sum(row["Raw Missing Cells"] for row in gap_records)
    imputed = sum(row["Total Imputed Cells"] for row in gap_records)
    remaining = sum(row["Remaining Missing Cells"] for row in gap_records)
    changed = sum(row["Observed Cells Changed"] for row in gap_records)
    lower_bound_adjusted = sum(
        row["Lower Bound Adjusted Cells"] for row in gap_records
    )
    long_imputed = sum(row["Long Gap Imputed Cells"] for row in gap_records)
    print("=" * 60)
    print("NAKDONG KALMAN PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Input:\n{INPUT_FILE}\n")
    print(f"Output Data:\n{OUTPUT_FILE}\n")
    print(f"Output Parameters:\n{PARAM_FILE}\n")
    print(f"Python:\n{Path(__file__).resolve()}\n")
    print(f"Stations:\n{EXPECTED_STATIONS}\n")
    print(f"Variables:\n{EXPECTED_VARIABLES}\n")
    print(f"Independent Kalman models:\n{len(parameter_records)}\n")
    print(f"Common Period:\n{COMMON_START}\nto\n{COMMON_END}\n")
    print(f"Training:\n{TRAIN_START}\nto\n{TRAIN_END}\n")
    print(f"Validation:\n{VALIDATION_START}\nto\n{VALIDATION_END}\n")
    print(f"Test:\n{TEST_START}\nto\n{TEST_END}\n")
    print(f"Maximum Imputed Gap:\n{MAX_IMPUTABLE_GAP_HOURS} hours\n")
    print("Method:\nCausal Univariate Kalman Filter\n")
    print("State Model:\nLocal Linear Trend\n")
    print("Parameter Fitting:\nTRAINING ONLY\n")
    print("Smoother:\nNOT USED\n")
    print(f"Raw Missing Cells:\n{raw_missing}\n")
    print(f"Imputed Cells:\n{imputed}\n")
    print(f"Remaining Missing Cells:\n{remaining}\n")
    print(f"Raw Observed Values Changed:\n{changed}\n")
    print(
        "Negative Kalman Estimates Floored to Zero:\n"
        f"{lower_bound_adjusted}\n"
    )
    print(f"Long Gap Imputed Cells:\n{long_imputed}\n")
    print("Kalman Fit Failures:\n0\n")
    print(f"Parameter Records:\n{len(parameter_records)}\n")
    print("FINAL STATUS:\nPASS")
    print("=" * 60)


def main() -> int:
    execution_time = datetime.now().astimezone().replace(tzinfo=None)
    deps = load_dependencies()
    if deps is None:
        return 4

    if any(BASE_DIR.is_relative_to(root) for root in (CODE, DATA)):
        raise ValueError("Choose NAKDONG_OUT outside both code and data.")
    BASE_DIR.mkdir(parents=True, exist_ok=False)
    print("=" * 78)
    print("NAKDONG CAUSAL UNIVARIATE KALMAN PROCESSING")
    print("=" * 78)
    print(f"Input      : {INPUT_FILE}")
    print(f"Output data: {OUTPUT_FILE}")
    print(f"Parameters : {PARAM_FILE}")
    print("Prechecking all station sheets...")

    precheck = precheck_input(deps)
    issues = list(precheck.issues)
    parameter_records: list[dict[str, Any]] = []
    gap_records: list[dict[str, Any]] = []

    if has_critical_issues(issues):
        try:
            write_parameter_workbook(
                deps, precheck, parameter_records, gap_records, issues,
                "FAIL", TEMP_PARAM_FILE, execution_time,
            )
            os.replace(TEMP_PARAM_FILE, PARAM_FILE)
        finally:
            cleanup_temporary_files()
        print_failure("PRECHECK_FAIL", issues)
        return 2

    print("Precheck PASS. Starting 114 TRAIN-only model fits...")
    try:
        process_workbook(
            deps,
            precheck,
            issues,
            parameter_records,
            gap_records,
        )
        if len(parameter_records) != EXPECTED_SERIES:
            raise PipelineFailure(
                f"Parameter record count is {len(parameter_records)}, "
                f"expected {EXPECTED_SERIES}."
            )
        if len(gap_records) != EXPECTED_SERIES:
            raise PipelineFailure(
                f"Gap summary count is {len(gap_records)}, "
                f"expected {EXPECTED_SERIES}."
            )
        if has_critical_issues(issues):
            raise PipelineFailure("Critical QA issue detected")

        write_parameter_workbook(
            deps, precheck, parameter_records, gap_records, issues,
            "PASS", TEMP_PARAM_FILE, execution_time,
        )
        if not TEMP_OUTPUT_FILE.exists() or TEMP_OUTPUT_FILE.stat().st_size == 0:
            raise PipelineFailure("Temporary data workbook was not created")
        if not TEMP_PARAM_FILE.exists() or TEMP_PARAM_FILE.stat().st_size == 0:
            raise PipelineFailure("Temporary parameter workbook was not created")

        os.replace(TEMP_OUTPUT_FILE, OUTPUT_FILE)
        os.replace(TEMP_PARAM_FILE, PARAM_FILE)
    except Exception as exc:
        add_issue(
            issues, "CRITICAL", "-", "-", "-",
            "PIPELINE_FAILURE", "-", "-", repr(exc),
        )
        try:
            write_parameter_workbook(
                deps, precheck, parameter_records, gap_records, issues,
                "FAIL", TEMP_PARAM_FILE, execution_time,
            )
            os.replace(TEMP_PARAM_FILE, PARAM_FILE)
        except Exception:
            traceback.print_exc()
        finally:
            if TEMP_OUTPUT_FILE.exists():
                TEMP_OUTPUT_FILE.unlink()
            if TEMP_PARAM_FILE.exists():
                TEMP_PARAM_FILE.unlink()
        print_failure("KALMAN_QA_FAIL", issues)
        print()
        traceback.print_exc()
        return 3

    print_success_summary(gap_records, parameter_records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

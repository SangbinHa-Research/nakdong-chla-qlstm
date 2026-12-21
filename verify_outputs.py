"""Compare an independently recomputed Test workbook with the archived 456 records."""
import argparse
from itertools import zip_longest
import json
import math
import os
from numbers import Number
from pathlib import Path

from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent

BOOK = "Nakdong_DL_Test_Metrics.xlsx"
TOLERANCE = 1e-10
DETAIL = "02_전체_상세결과"
METRICS = ("RMSE", "MAE", "R2", "Bias")


def compare_book(archive, generated):
    if archive.samefile(generated):
        raise ValueError("Supply a separately generated workbook.")
    stats = {"file": archive.name, "cells": 0, "metric_values": 0, "max_abs_difference": 0.0,
             "discrepancies": 0, "locations": [], "absolute_tolerance": TOLERANCE}
    first = load_workbook(archive, read_only=True, data_only=True, keep_links=False)
    try:
        second = load_workbook(generated, read_only=True, data_only=True, keep_links=False)
        try:
            if first.sheetnames != ["00_Guide", DETAIL] or second.sheetnames != first.sheetnames:
                raise ValueError("Unexpected worksheet names or order.")
            if first[DETAIL].max_row != 457 or first[DETAIL].max_column != 17:
                raise ValueError("Unexpected size of the archived Test worksheet.")
            for a, b in zip(first, second, strict=True):
                rows = zip_longest(a.values, b.values, fillvalue=())
                for i, (left, right) in enumerate(rows, 1):
                    if a.title == DETAIL and i == 1 and left[8:12] != METRICS:
                        raise ValueError("Unexpected measure columns.")
                    for j, (x, y) in enumerate(zip_longest(left, right), 1):
                        is_metric = a.title == DETAIL and i > 1 and 9 <= j <= 12
                        if not is_metric and x is None and y is None:
                            continue
                        stats["cells"] += 1
                        if is_metric:
                            if not isinstance(x, Number) or not math.isfinite(x):
                                raise ValueError(f"Invalid reference metric at row {i}, column {j}")
                            if isinstance(y, Number) and not isinstance(y, bool) and math.isfinite(y):
                                delta = abs(x - y)
                                stats["metric_values"] += 1
                                stats["max_abs_difference"] = max(stats["max_abs_difference"], delta)
                                if delta <= TOLERANCE:
                                    continue
                        elif x == y:
                            continue
                        stats["discrepancies"] += 1
                        if len(stats["locations"]) < 10:
                            stats["locations"].append([a.title, i, j])
        finally:
            second.close()
    finally:
        first.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("NAKDONG_DATA", ROOT.parent / "Zenodo2")))
    ap.add_argument("--analysis", type=Path, required=True,
                    help="Output directory of 06_Evaluation/Nakdong_DL_Test_Metrics_Excel.py")
    ap.add_argument("--out", type=Path, required=True, help="New directory for outputs.json")
    args = ap.parse_args()
    data = args.data.resolve(strict=True)
    analysis = args.analysis.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or any(out.is_relative_to(p) for p in (ROOT, data, analysis)):
        ap.error("Choose a new output directory outside the inputs.")
    stats = compare_book(data / "06_Performance_Metrics" / BOOK, analysis / BOOK)
    passed = stats["metric_values"] == 456 * 4 and stats["discrepancies"] == 0
    out.mkdir(parents=True, exist_ok=False)
    with (out / "outputs.json").open("x", encoding="utf-8") as f:
        json.dump(dict(passed=passed, workbooks=[stats]), f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Compared {stats['metric_values']} metric values. Discrepancies: {stats['discrepancies']}.")
    if not passed:
        raise SystemExit("Workbook comparison failed. See outputs.json for the first discrepancies.")


if __name__ == "__main__":
    main()

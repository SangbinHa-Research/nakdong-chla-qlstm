"""Build shared training and validation indices for DeepLSTM and QLSTM.

Both models consume the same rows within a horizon. Test targets are excluded.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

from openpyxl import __version__ as openpyxl_version
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NAKDONG_DATA", HERE.parents[1] / "Zenodo2")).resolve()
WORK = Path(os.environ.get("NAKDONG_OUT", HERE.parents[1] / "runs" / "preparation")).resolve()
OUT = (WORK / "02_Kalman_Data/Common/common_index_outputs").resolve()
AUDIT = ROOT / "02_Kalman_Data/Common/audit_outputs/data_audit.json"
SOURCES = {
    "Kalman": ROOT / "02_Kalman_Data/Nakdong_Kalman.xlsx",
    "Raw": ROOT / "01_Raw_Data/Nakdong_Raw.xlsx",
}
HORIZONS = (1, 6, 12, 24)
FIRST = datetime(2013, 11, 11, 12)
TRAIN_END = datetime(2021, 12, 31, 23)
VAL_START = datetime(2022, 1, 1, 0)
VAL_END = datetime(2023, 12, 31, 23)
HOUR = timedelta(hours=1)
LOOKBACK = 24
N_ROWS = int((VAL_END - FIRST) / HOUR) + 1
HEADERS = (
    "Station", "Origin_Time", "Input_Start", "Input_End", "Target_Time",
    "Forecast_Horizon", "Split", "Kalman_24h_Complete",
    "Raw_Target_Available",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def finite_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def stamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def prefix_sums(values: list[bool]) -> list[int]:
    result = [0]
    for value in values:
        result.append(result[-1] + int(value))
    return result


def load_station(books: dict, station: str) -> tuple[list[datetime], list[bool], list[bool]]:
    """Read only through Validation end; never touch Test target/value rows."""
    sheets = {key: book[station] for key, book in books.items()}
    rows = {key: sheets[key].iter_rows(min_row=2, max_row=N_ROWS + 1, values_only=True)
            for key in sheets}
    timestamps: list[datetime] = []
    kalman_complete: list[bool] = []
    raw_available: list[bool] = []
    for idx in range(N_ROWS):
        pair = {key: next(iterator, None) for key, iterator in rows.items()}
        if any(value is None for value in pair.values()):
            raise RuntimeError(f"{station} row {idx + 2}: workbook ended before Validation end")
        expected = FIRST + idx * HOUR
        if any(value[0] != expected for value in pair.values()):
            raise RuntimeError(f"{station} row {idx + 2}: cross-workbook hourly timestamp mismatch")
        kal, raw = pair["Kalman"], pair["Raw"]
        timestamps.append(expected)
        kalman_complete.append(all(finite_number(value) for value in kal[1:7]))
        raw_available.append(finite_number(raw[6]))
    return timestamps, kalman_complete, raw_available


def precheck() -> tuple[dict, dict[str, str]]:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if audit.get("audit_status") != "PASS" or len(audit.get("stations", {})) != 19 or audit.get("issues"):
        raise RuntimeError("Stage 2 Data Audit must be PASS for all 19 stations with no issues")
    expected = audit["expected"]
    if expected["first"] != str(FIRST) or expected["validation_end"] != str(VAL_END):
        raise RuntimeError("Stage 2 temporal boundaries differ from Stage 3")
    if list(audit["schema"]["expected_station_order"]) != list(audit["stations"]):
        raise RuntimeError("Stage 2 station order differs from audited records")
    hashes = {name: file_sha256(path) for name, path in SOURCES.items()}
    for name, current_hash in hashes.items():
        if current_hash != audit["inputs"][name]["sha256"]:
            raise RuntimeError(f"{name} Excel hash changed since Stage 2")
    return audit, hashes


def open_gzip_writer(path: Path) -> tuple[io.TextIOWrapper, gzip.GzipFile, io.BufferedWriter]:
    binary = path.open("wb")
    compressed = gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0, compresslevel=6)
    text = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
    return text, compressed, binary


def verify_index(path: Path, horizon: int, expected_rows: int) -> str:
    """Read the completed gzip to check CRC, schema, row count, and key rules."""
    count = 0
    previous_station = None
    previous_origin = None
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HEADERS:
            raise RuntimeError(f"{path.name}: CSV schema mismatch")
        for row in reader:
            count += 1
            if int(row["Forecast_Horizon"]) != horizon:
                raise RuntimeError(f"{path.name}: wrong horizon at row {count}")
            if row["Kalman_24h_Complete"] != "True" or row["Raw_Target_Available"] != "True":
                raise RuntimeError(f"{path.name}: an ineligible sample was included")
            origin = datetime.fromisoformat(row["Origin_Time"])
            target = datetime.fromisoformat(row["Target_Time"])
            start = datetime.fromisoformat(row["Input_Start"])
            if row["Input_End"] != row["Origin_Time"] or start != origin - 23 * HOUR or target != origin + horizon * HOUR:
                raise RuntimeError(f"{path.name}: time relationship failed at row {count}")
            if target <= TRAIN_END:
                correct_split = "Training"
            elif VAL_START <= target <= VAL_END:
                correct_split = "Validation"
            else:
                raise RuntimeError(f"{path.name}: forbidden target time at row {count}")
            if row["Split"] != correct_split:
                raise RuntimeError(f"{path.name}: wrong target-time split at row {count}")
            station = row["Station"]
            if station == previous_station and previous_origin is not None and origin <= previous_origin:
                raise RuntimeError(f"{path.name}: duplicate or reversed origin at row {count}")
            previous_station, previous_origin = station, origin
    if count != expected_rows:
        raise RuntimeError(f"{path.name}: expected {expected_rows} rows, read {count}")
    return file_sha256(path)


def build() -> dict:
    started = perf_counter()
    audit, source_hashes = precheck()
    books = {name: load_workbook(path, read_only=True, data_only=True)
             for name, path in SOURCES.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    destinations = {h: OUT / f"common_index_h{h:02d}_train_validation.csv.gz" for h in HORIZONS}
    temp_paths = {h: OUT / f"common_index_h{h:02d}_train_validation.csv.gz.part" for h in HORIZONS}
    handles = {h: open_gzip_writer(temp_paths[h]) for h in HORIZONS}
    writers = {h: csv.writer(handles[h][0], lineterminator="\n") for h in HORIZONS}
    for writer in writers.values():
        writer.writerow(HEADERS)
    counts = {h: {"total": 0, "Training": 0, "Validation": 0,
                  "by_station": {}}
              for h in HORIZONS}
    try:
        for station in audit["schema"]["expected_station_order"]:
            timestamps, kal_good, raw_good = load_station(books, station)
            missing_prefix = prefix_sums([not good for good in kal_good])
            for h in HORIZONS:
                record = counts[h]
                station_counts = {"Training": 0, "Validation": 0}
                writer = writers[h]
                for origin_idx in range(LOOKBACK - 1, N_ROWS - h):
                    if missing_prefix[origin_idx + 1] != missing_prefix[origin_idx + 1 - LOOKBACK]:
                        continue
                    target_idx = origin_idx + h
                    if not raw_good[target_idx]:
                        continue
                    origin, target = timestamps[origin_idx], timestamps[target_idx]
                    split = "Training" if target <= TRAIN_END else "Validation"
                    if split == "Validation" and target < VAL_START:
                        raise RuntimeError("Unexpected split gap")
                    writer.writerow((
                        station, stamp(origin), stamp(timestamps[origin_idx + 1 - LOOKBACK]),
                        stamp(origin), stamp(target), h, split, True, True,
                    ))
                    record["total"] += 1
                    record[split] += 1
                    station_counts[split] += 1
                record["by_station"][station] = station_counts
            print(f"INDEX {len(counts[HORIZONS[0]]['by_station'])}/19 {station}", flush=True)
    finally:
        for text, compressed, binary in handles.values():
            text.close()  # closes gzip; explicit binary close releases the file
            binary.close()
        for book in books.values():
            book.close()
    for h in HORIZONS:
        os.replace(temp_paths[h], destinations[h])
    files = {}
    for h in HORIZONS:
        files[str(h)] = {"path": destinations[h].name, "sha256": verify_index(destinations[h], h, counts[h]["total"]),
                         "bytes": destinations[h].stat().st_size, "rows": counts[h]["total"]}
        print(f"VERIFY h={h} rows={counts[h]['total']}", flush=True)
    return {
        "stage": 3, "status": "PASS", "horizons": list(HORIZONS),
        "test_seal": "No Test Raw target values, eligibility flags, or Test index were read or generated.",
        "eligibility": "24 complete Kalman rows, 6 variables and a finite future raw target",
        "split_rule": "Split by Target_Time=t+h; prior-split historical inputs are allowed.",
        "shared_model_contract": "Both models use identical ordered samples within each horizon.",
        "input_sha256": source_hashes, "stage2_audit_sha256": file_sha256(AUDIT),
        "code_sha256": file_sha256(Path(__file__)),
        "environment": {"python": platform.python_version(), "openpyxl": openpyxl_version,
                        "platform": platform.platform()},
        "output_files": files, "counts": counts,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }

if __name__ == "__main__":
    if any(OUT.is_relative_to(root) for root in (HERE.parent, ROOT)):
        raise ValueError("Choose NAKDONG_OUT outside both code and data.")
    OUT.mkdir(parents=True, exist_ok=False)
    result = build()
    with (OUT / "common_index_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

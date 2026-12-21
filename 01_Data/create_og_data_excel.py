#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Create OG_DATA.xlsx from 19 specified Nakdong station CSV files.

Only the explicitly listed station CSV files in the scoped CSV directory are
used as data sources. Each station becomes one worksheet named with its agreed
English station name. The full research period and six common measurement
fields are fixed below.

Raw ND, -999 and blank values are retained. No interpolation, imputation,
outlier removal, unit conversion or sensor merging is performed.
"""

from __future__ import annotations

import csv
import math
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import xlsxwriter


CODE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NAKDONG_DATA", CODE.parent / "Zenodo2")).resolve()
WORK = Path(os.environ.get("NAKDONG_OUT", CODE.parent / "runs" / "preparation")).resolve()
OUTPUT_PATH = WORK / "01_Raw_Data" / "OG_DATA.xlsx"
TEMP_OUTPUT_PATH = OUTPUT_PATH.with_suffix(".tmp.xlsx")

COMMON_START = datetime(2013, 11, 11, 12, 0, 0)
COMMON_END = datetime(2025, 12, 29, 11, 0, 0)
EXPECTED_HOURLY_ROWS = (
    int((COMMON_END - COMMON_START).total_seconds() // 3600) + 1
)

# (site code, Korean name, agreed English worksheet name)
STATIONS: list[tuple[str, str, str]] = [
    ("S02001", "성서", "Seongseo"),
    ("S02002", "고령", "Goryeong"),
    ("S02003", "왜관", "Waegwan"),
    ("S02004", "강창", "Gangchang"),
    ("S02005", "적포", "Jeokpo"),
    ("S02006", "청암", "Cheongam"),
    ("S02007", "칠서", "Chilseo"),
    ("S02008", "창암", "Changam"),
    ("S02009", "다산", "Dasan"),
    ("S02011", "안동", "Andong"),
    ("S02013", "진주", "Jinju"),
    ("S02014", "풍양", "Pungyang"),
    ("S02015", "칠곡", "Chilgok"),
    ("S02017", "상동", "Sangdong"),
    ("S02020", "신암", "Sinam"),
    ("S02021", "도개", "Dogae"),
    ("S02022", "회상", "Hoesang"),
    ("S02023", "안동댐하류", "Andong Dam Downstream"),
    ("S02024", "남강", "Namgang"),
]

# (source column code, English Excel header)
OUTPUT_COLUMNS: list[tuple[str, str]] = [
    ("MESURE_DT", "Measurement DateTime"),
    ("IEM_WTRTP", "Water Temperature (°C)"),
    ("IEM_PH", "pH (dimensionless)"),
    ("IEM_EC", "Electrical Conductivity (μS/cm)"),
    ("IEM_DOC", "Dissolved Oxygen (mg/L)"),
    ("IEM_TOC", "Total Organic Carbon (mg/L)"),
    ("IEM_CHLA", "Chlorophyll-a (mg/m³)"),
]

SOURCE_CODE_PATTERN = re.compile(r"\[([^\[\]]+)\]\s*$")
DATE_FORMATS = (
    "%Y-%m-%d %Hh",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y%m%d%H%M%S",
)


def source_csv_path(site_code: str, korean_name: str) -> Path:
    """Return the one exact source filename authorized for this station."""
    # Use a fresh 31-station export only when the caller selects it explicitly.
    collected = os.environ.get("NAKDONG_COLLECTED_CSV")
    if collected:
        return Path(collected) / f"{site_code}_{korean_name}_20120701_20260630.csv"
    return DATA / "01_Raw_Data/Station_CSV" / f"{site_code}_{korean_name}_20131111_20251229.csv"


def extract_source_code(header: str) -> str:
    match = SOURCE_CODE_PATTERN.search(header.strip())
    return (match.group(1) if match else header).strip().upper()


def build_header_index(headers: list[str], source_path: Path) -> dict[str, int]:
    wanted = {code for code, _ in OUTPUT_COLUMNS}
    result: dict[str, int] = {}

    for index, header in enumerate(headers):
        code = extract_source_code(header)
        if code not in wanted:
            continue
        if code in result:
            raise RuntimeError(
                f"{source_path.name}: source code {code} occurs more than once."
            )
        result[code] = index

    missing = [code for code, _ in OUTPUT_COLUMNS if code not in result]
    if missing:
        raise RuntimeError(
            f"{source_path.name}: required columns are missing: "
            + ", ".join(missing)
        )
    return result


def parse_measurement_datetime(value: str, source_path: Path, line_number: int) -> datetime:
    text = value.strip()
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format)
        except ValueError:
            continue
    raise RuntimeError(
        f"{source_path.name}, CSV line {line_number}: "
        f"cannot parse measurement datetime {value!r}."
    )


def validate_configuration() -> None:
    if len(STATIONS) != 19:
        raise RuntimeError(f"Exactly 19 stations are required, found {len(STATIONS)}.")

    site_codes = [site_code for site_code, _, _ in STATIONS]
    sheet_names = [sheet_name for _, _, sheet_name in STATIONS]
    if len(site_codes) != len(set(site_codes)):
        raise RuntimeError("Duplicate station codes exist in STATIONS.")
    if len(sheet_names) != len(set(sheet_names)):
        raise RuntimeError("Duplicate English worksheet names exist in STATIONS.")

    forbidden = re.compile(r"[\[\]:*?/\\]")
    for sheet_name in sheet_names:
        if not sheet_name or len(sheet_name) > 31:
            raise RuntimeError(
                f"Invalid Excel worksheet name length: {sheet_name!r}"
            )
        if forbidden.search(sheet_name):
            raise RuntimeError(
                f"Invalid character in Excel worksheet name: {sheet_name!r}"
            )

    missing_files = [
        source_csv_path(site_code, korean_name).name
        for site_code, korean_name, _ in STATIONS
        if not source_csv_path(site_code, korean_name).exists()
    ]
    if missing_files:
        raise RuntimeError(
            "The following required source CSV files do not exist:\n  - "
            + "\n  - ".join(missing_files)
        )


def write_measurement_value(
    worksheet: Any,
    row: int,
    column: int,
    raw_value: str,
) -> None:
    """Write numbers as Excel numbers and preserve ND/-999/text/blank meanings."""
    text = raw_value.strip()
    if text == "":
        worksheet.write_blank(row, column, None)
        return

    try:
        number = float(text)
    except ValueError:
        worksheet.write_string(row, column, text)
        return

    if math.isfinite(number):
        worksheet.write_number(row, column, number)
    else:
        # Preserve non-finite source tokens as text rather than Excel errors.
        worksheet.write_string(row, column, text)


def write_station_sheet(
    workbook: xlsxwriter.Workbook,
    site_code: str,
    korean_name: str,
    sheet_name: str,
    header_format: Any,
    date_format: Any,
) -> int:
    source_path = source_csv_path(site_code, korean_name)
    worksheet = workbook.add_worksheet(sheet_name)

    for column, (_, english_header) in enumerate(OUTPUT_COLUMNS):
        worksheet.write(0, column, english_header, header_format)

    worksheet.freeze_panes(1, 1)
    worksheet.set_column(0, 0, 22)
    worksheet.set_column(1, 1, 24)
    worksheet.set_column(2, 6, 31)

    output_row = 1
    first_datetime: datetime | None = None
    last_datetime: datetime | None = None
    previous_datetime: datetime | None = None

    with source_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.reader(source_file)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise RuntimeError(f"Empty source CSV: {source_path.name}") from exc

        header_index = build_header_index(headers, source_path)

        for line_number, row in enumerate(reader, start=2):
            if len(row) < len(headers):
                row.extend([""] * (len(headers) - len(row)))

            date_text = row[header_index["MESURE_DT"]]
            measured_at = parse_measurement_datetime(
                date_text, source_path, line_number
            )
            if measured_at < COMMON_START or measured_at > COMMON_END:
                continue

            if previous_datetime is not None:
                expected_next = previous_datetime + timedelta(hours=1)
                if measured_at != expected_next:
                    raise RuntimeError(
                        f"{source_path.name}: hourly sequence error; "
                        f"expected {expected_next:%Y-%m-%d %H:%M:%S}, "
                        f"found {measured_at:%Y-%m-%d %H:%M:%S}."
                    )

            worksheet.write_datetime(
                output_row, 0, measured_at, date_format
            )
            for output_column, (source_code, _) in enumerate(
                OUTPUT_COLUMNS[1:], start=1
            ):
                write_measurement_value(
                    worksheet,
                    output_row,
                    output_column,
                    row[header_index[source_code]],
                )

            if first_datetime is None:
                first_datetime = measured_at
            last_datetime = measured_at
            previous_datetime = measured_at
            output_row += 1

    written_rows = output_row - 1
    if first_datetime != COMMON_START:
        raise RuntimeError(
            f"{source_path.name}: first output time is {first_datetime}, "
            f"expected {COMMON_START}."
        )
    if last_datetime != COMMON_END:
        raise RuntimeError(
            f"{source_path.name}: last output time is {last_datetime}, "
            f"expected {COMMON_END}."
        )
    if written_rows != EXPECTED_HOURLY_ROWS:
        raise RuntimeError(
            f"{source_path.name}: wrote {written_rows:,} hourly rows, "
            f"expected {EXPECTED_HOURLY_ROWS:,}."
        )

    worksheet.autofilter(0, 0, written_rows, len(OUTPUT_COLUMNS) - 1)
    return written_rows


def main() -> int:
    validate_configuration()
    if any(OUTPUT_PATH.resolve().is_relative_to(root) for root in (CODE, DATA)):
        raise ValueError("Choose NAKDONG_OUT outside both code and data.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=False)

    print("=" * 78)
    print("CREATE OG_DATA.XLSX")
    print("=" * 78)
    print(f"Period     : {COMMON_START:%Y-%m-%d %H:%M:%S}")
    print(f"             through {COMMON_END:%Y-%m-%d %H:%M:%S} (inclusive)")
    print(f"Stations   : {len(STATIONS)}")
    print(f"Fields     : {len(OUTPUT_COLUMNS) - 1} measurements + datetime")
    print(f"Output     : {OUTPUT_PATH}")
    print("Data policy: raw values / no imputation / no interpolation")

    try:
        with xlsxwriter.Workbook(
            TEMP_OUTPUT_PATH,
            {"constant_memory": True, "strings_to_numbers": False},
        ) as workbook:
            workbook.set_properties(
                {
                    "title": "Nakdong River 19 Stations Full-Period Data",
                    "subject": "Raw hourly water-quality observations",
                    "author": "NakdongFFT research workflow",
                    "comments": (
                        "Source: explicitly listed station CSV files. "
                        "No imputation or interpolation."
                    ),
                }
            )
            header_format = workbook.add_format(
                {
                    "bold": True,
                    "align": "center",
                    "valign": "vcenter",
                    "bg_color": "#D9EAF7",
                    "border": 1,
                }
            )
            date_format = workbook.add_format(
                {"num_format": "yyyy-mm-dd hh:mm:ss"}
            )

            for index, (site_code, korean_name, sheet_name) in enumerate(
                STATIONS, start=1
            ):
                rows = write_station_sheet(
                    workbook,
                    site_code,
                    korean_name,
                    sheet_name,
                    header_format,
                    date_format,
                )
                print(
                    f"[{index:02d}/{len(STATIONS):02d}] "
                    f"{sheet_name} <- {site_code}_{korean_name} | "
                    f"rows={rows:,}"
                )

        if not TEMP_OUTPUT_PATH.exists() or TEMP_OUTPUT_PATH.stat().st_size == 0:
            raise RuntimeError("Temporary Excel workbook was not created.")
        os.replace(TEMP_OUTPUT_PATH, OUTPUT_PATH)

    finally:
        if TEMP_OUTPUT_PATH.exists():
            TEMP_OUTPUT_PATH.unlink()

    print("-" * 78)
    print(f"PASS: {OUTPUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

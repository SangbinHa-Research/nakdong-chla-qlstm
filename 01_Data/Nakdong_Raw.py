#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Extract the fixed common period from the intermediate OG_DATA.xlsx.

Input
-----
OG_DATA.xlsx in the preparation directory under 01_Raw_Data.

Inclusive period
----------------
2013-11-11 12:00:00 through 2025-12-29 11:00:00.

Output
------
Nakdong_Raw.xlsx in the same directory. The 19 English worksheet names,
seven English headers, numeric values, -999, and blank cells are retained.
ND tokens are written as blank cells. No interpolation, imputation, or unit
conversion is applied.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import xlsxwriter
from openpyxl import load_workbook


CODE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NAKDONG_DATA", CODE.parent / "Zenodo2")).resolve()
WORK = Path(os.environ.get("NAKDONG_OUT", CODE.parent / "runs" / "preparation")).resolve()
INPUT_PATH = WORK / "01_Raw_Data" / "OG_DATA.xlsx"
OUTPUT_PATH = INPUT_PATH.with_name("Nakdong_Raw.xlsx")
TEMP_OUTPUT_PATH = OUTPUT_PATH.with_suffix(".tmp.xlsx")

PERIOD_START = datetime(2013, 11, 11, 12, 0, 0)
PERIOD_END = datetime(2025, 12, 29, 11, 0, 0)
EXPECTED_DATA_ROWS = (
    int((PERIOD_END - PERIOD_START).total_seconds() // 3600) + 1
)
EXPECTED_SHEET_COUNT = 19

EXPECTED_HEADERS = (
    "Measurement DateTime",
    "Water Temperature (°C)",
    "pH (dimensionless)",
    "Electrical Conductivity (μS/cm)",
    "Dissolved Oxygen (mg/L)",
    "Total Organic Carbon (mg/L)",
    "Chlorophyll-a (mg/m³)",
)

DATE_TEXT_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %Hh",
)


def parse_datetime(value: Any, sheet_name: str, excel_row: int) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)

    if isinstance(value, str):
        text = value.strip()
        for date_format in DATE_TEXT_FORMATS:
            try:
                return datetime.strptime(text, date_format)
            except ValueError:
                continue

    raise RuntimeError(
        f"{sheet_name}, row {excel_row}: "
        f"cannot parse Measurement DateTime value {value!r}."
    )


def write_preserved_value(
    worksheet: Any,
    row_index: int,
    column_index: int,
    value: Any,
    date_format: Any,
) -> None:
    """Write a source value without changing its scientific meaning."""
    if value is None:
        worksheet.write_blank(row_index, column_index, None)
    elif isinstance(value, datetime):
        worksheet.write_datetime(
            row_index,
            column_index,
            value.replace(tzinfo=None),
            date_format,
        )
    elif isinstance(value, bool):
        worksheet.write_boolean(row_index, column_index, value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric_value = float(value)
        if math.isfinite(numeric_value):
            worksheet.write_number(
                row_index, column_index, numeric_value
            )
        else:
            worksheet.write_string(
                row_index, column_index, str(value)
            )
    elif isinstance(value, str):
        # ND is a non-detect/missing token in this workflow and must become
        # an actual blank cell. Other strings are preserved for later QA.
        if value.strip().upper() == "ND":
            worksheet.write_blank(row_index, column_index, None)
        else:
            worksheet.write_string(row_index, column_index, value)
    else:
        worksheet.write_string(row_index, column_index, str(value))


def copy_filtered_sheet(
    source_worksheet: Any,
    output_workbook: xlsxwriter.Workbook,
    header_format: Any,
    date_format: Any,
) -> int:
    sheet_name = source_worksheet.title
    output_worksheet = output_workbook.add_worksheet(sheet_name)

    header_row = next(
        source_worksheet.iter_rows(
            min_row=1,
            max_row=1,
            values_only=True,
        )
    )
    if tuple(header_row) != EXPECTED_HEADERS:
        raise RuntimeError(
            f"{sheet_name}: unexpected headers.\n"
            f"Expected: {EXPECTED_HEADERS}\n"
            f"Found   : {tuple(header_row)}"
        )

    for column_index, header in enumerate(EXPECTED_HEADERS):
        output_worksheet.write(
            0, column_index, header, header_format
        )

    output_worksheet.freeze_panes(1, 1)
    output_worksheet.set_column(0, 0, 22)
    output_worksheet.set_column(1, 1, 24)
    output_worksheet.set_column(2, 6, 31)

    output_row = 1
    first_written: datetime | None = None
    last_written: datetime | None = None
    previous_written: datetime | None = None

    source_rows = source_worksheet.iter_rows(
        min_row=2,
        max_col=len(EXPECTED_HEADERS),
        values_only=True,
    )
    for source_excel_row, values in enumerate(source_rows, start=2):
        measured_at = parse_datetime(
            values[0], sheet_name, source_excel_row
        )
        if measured_at < PERIOD_START:
            continue
        if measured_at > PERIOD_END:
            # OG_DATA sheets were validated and sorted chronologically.
            break

        if previous_written is not None:
            expected_next = previous_written + timedelta(hours=1)
            if measured_at != expected_next:
                raise RuntimeError(
                    f"{sheet_name}: hourly sequence error; "
                    f"expected {expected_next:%Y-%m-%d %H:%M:%S}, "
                    f"found {measured_at:%Y-%m-%d %H:%M:%S}."
                )

        output_worksheet.write_datetime(
            output_row, 0, measured_at, date_format
        )
        for column_index, value in enumerate(values[1:], start=1):
            write_preserved_value(
                output_worksheet,
                output_row,
                column_index,
                value,
                date_format,
            )

        if first_written is None:
            first_written = measured_at
        last_written = measured_at
        previous_written = measured_at
        output_row += 1

    written_rows = output_row - 1
    if first_written != PERIOD_START:
        raise RuntimeError(
            f"{sheet_name}: first output time is {first_written}, "
            f"expected {PERIOD_START}."
        )
    if last_written != PERIOD_END:
        raise RuntimeError(
            f"{sheet_name}: last output time is {last_written}, "
            f"expected {PERIOD_END}."
        )
    if written_rows != EXPECTED_DATA_ROWS:
        raise RuntimeError(
            f"{sheet_name}: wrote {written_rows:,} rows, "
            f"expected {EXPECTED_DATA_ROWS:,}."
        )

    output_worksheet.autofilter(
        0,
        0,
        written_rows,
        len(EXPECTED_HEADERS) - 1,
    )
    return written_rows


def validate_input_workbook(source_workbook: Any) -> None:
    if len(source_workbook.sheetnames) != EXPECTED_SHEET_COUNT:
        raise RuntimeError(
            f"OG_DATA.xlsx must contain {EXPECTED_SHEET_COUNT} sheets, "
            f"but found {len(source_workbook.sheetnames)}."
        )

    duplicate_names = {
        name
        for name in source_workbook.sheetnames
        if source_workbook.sheetnames.count(name) > 1
    }
    if duplicate_names:
        raise RuntimeError(
            "Duplicate worksheet names: "
            + ", ".join(sorted(duplicate_names))
        )


def main() -> int:
    if not INPUT_PATH.exists() or INPUT_PATH.stat().st_size == 0:
        raise RuntimeError(f"Input workbook not found: {INPUT_PATH}")

    if any(OUTPUT_PATH.resolve().is_relative_to(root) for root in (CODE, DATA)):
        raise ValueError("Choose NAKDONG_OUT outside both code and data.")
    if OUTPUT_PATH.exists() or TEMP_OUTPUT_PATH.exists():
        raise FileExistsError("Use a new preparation directory for this run.")

    print("=" * 78)
    print("CREATE NAKDONG_RAW.XLSX")
    print("=" * 78)
    print(f"Input      : {INPUT_PATH}")
    print(f"Period     : {PERIOD_START:%Y-%m-%d %H:%M:%S}")
    print(
        f"             through "
        f"{PERIOD_END:%Y-%m-%d %H:%M:%S} (inclusive)"
    )
    print(f"Rows/sheet : {EXPECTED_DATA_ROWS:,}")
    print(f"Output     : {OUTPUT_PATH}")
    print(
        "Data policy: ND -> blank / -999 retained / "
        "no imputation / no interpolation"
    )

    source_workbook = load_workbook(
        INPUT_PATH,
        read_only=True,
        data_only=False,
    )

    try:
        validate_input_workbook(source_workbook)

        with xlsxwriter.Workbook(
            TEMP_OUTPUT_PATH,
            {
                "constant_memory": True,
                "strings_to_numbers": False,
            },
        ) as output_workbook:
            output_workbook.set_properties(
                {
                    "title": "Nakdong River Common-Period Raw Data",
                    "subject": (
                        "Filtered raw hourly water-quality observations"
                    ),
                    "author": "NakdongFFT research workflow",
                    "comments": (
                        "Source: Nakdong/OG_DATA.xlsx. "
                        "ND converted to blank; -999 retained. "
                        "No imputation or interpolation."
                    ),
                }
            )
            header_format = output_workbook.add_format(
                {
                    "bold": True,
                    "align": "center",
                    "valign": "vcenter",
                    "bg_color": "#D9EAF7",
                    "border": 1,
                }
            )
            date_format = output_workbook.add_format(
                {"num_format": "yyyy-mm-dd hh:mm:ss"}
            )

            for index, sheet_name in enumerate(
                source_workbook.sheetnames, start=1
            ):
                written_rows = copy_filtered_sheet(
                    source_workbook[sheet_name],
                    output_workbook,
                    header_format,
                    date_format,
                )
                print(
                    f"[{index:02d}/{EXPECTED_SHEET_COUNT:02d}] "
                    f"{sheet_name} | rows={written_rows:,}"
                )

        if (
            not TEMP_OUTPUT_PATH.exists()
            or TEMP_OUTPUT_PATH.stat().st_size == 0
        ):
            raise RuntimeError(
                "Temporary Nakdong_Raw workbook was not created."
            )
        os.replace(TEMP_OUTPUT_PATH, OUTPUT_PATH)

    finally:
        source_workbook.close()
        if TEMP_OUTPUT_PATH.exists():
            TEMP_OUTPUT_PATH.unlink()

    print("-" * 78)
    print(f"PASS: {OUTPUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Summarize exported Nsight Compute CSV files.

Supported inputs:
- default ncu --csv long format with Metric Name / Metric Value rows
- ncu --csv --page raw wide format with a units row

Missing metrics stay null. Units are reported because the raw page scales values
unless it was exported with --print-units base. Preamble lines such as ==PROF== are ignored.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

from ncu_metrics import CANDIDATES

# Collected metric names, then the names used by the default details page.
WANTED = CANDIDATES + (
    "Duration",
    "Memory Throughput",
    "Achieved Occupancy",
)


def clean_number(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    return None if text.lower() in {"", "n/a", "nan"} else text


def strip_preamble(text: str) -> str:
    lines = text.splitlines()
    start = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("=="):
            start = index + 1
            continue
        break
    return "\n".join(lines[start:]) + ("\n" if lines[start:] else "")


def read_rows(path: Path) -> tuple[str, list[str], list[dict[str, str]], dict[str, str], int]:
    raw = path.read_text(encoding="utf-8-sig")
    body = strip_preamble(raw)
    reader = csv.reader(io.StringIO(body))
    records = [row for row in reader if any(cell.strip() for cell in row)]
    if not records:
        return "empty", [], [], {}, 0
    header = [cell.strip() for cell in records[0]]
    data_records = records[1:]
    units: dict[str, str] = {}
    # ncu --csv --page raw writes a units row after the header. Kernel Name is empty there.
    if data_records and "Kernel Name" in header and "Metric Name" not in header:
        cells = [cell.strip() for cell in data_records[0]]
        kernel_index = header.index("Kernel Name")
        kernel_cell = cells[kernel_index] if kernel_index < len(cells) else ""
        if not kernel_cell:
            units = {name: unit for name, unit in zip(header, cells) if unit}
            data_records = data_records[1:]
    rows = []
    short_rows = sum(len(record) < len(header) for record in data_records)
    for record in data_records:
        padded = record + [""] * (len(header) - len(record))
        rows.append({header[i]: padded[i] for i in range(len(header))})
    if "Metric Name" in header and "Metric Value" in header:
        for row in rows:
            name = row.get("Metric Name", "").strip()
            unit = row.get("Metric Unit", "").strip()
            if name and unit:
                units[name] = unit
        return "ncu_long", header, rows, units, short_rows
    return "ncu_raw_or_wide", header, rows, units, short_rows


def summarize_long(rows: list[dict[str, str]]) -> list[dict[str, str | None]]:
    grouped: dict[tuple[str, str], dict[str, str | None]] = {}
    for row in rows:
        kernel = row.get("Kernel Name", "")
        launch_id = row.get("ID", "")
        key = (launch_id, kernel)
        entry = grouped.setdefault(
            key, {"ID": launch_id or None, "Kernel Name": kernel or None}
        )
        metric = row.get("Metric Name", "").strip()
        if metric:
            entry[metric] = clean_number(row.get("Metric Value"))
    summarized = []
    for entry in grouped.values():
        summarized.append({name: entry.get(name) for name in WANTED} | {
            "ID": entry.get("ID"),
            "Kernel Name": entry.get("Kernel Name"),
        })
    return summarized


def summarize_wide(header: list[str], rows: list[dict[str, str]]) -> list[dict[str, str | None]]:
    summarized = []
    for row in rows:
        item = {
            "ID": clean_number(row.get("ID")),
            "Kernel Name": clean_number(row.get("Kernel Name")),
        }
        for name in WANTED:
            item[name] = clean_number(row.get(name)) if name in header else None
        summarized.append(item)
    return summarized


def present_metrics(fmt: str, header: list[str], rows: list[dict[str, str]]) -> list[str]:
    if fmt == "ncu_long":
        names = {row.get("Metric Name", "").strip() for row in rows}
        return [name for name in WANTED if name in names]
    return [name for name in WANTED if name in header]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fmt, header, rows, units, short_rows = read_rows(args.csv)
    present = present_metrics(fmt, header, rows)
    summary = {
        "source": str(args.csv),
        "format": fmt,
        "columns_present": present,
        "units": {name: units[name] for name in present if name in units},
        "columns_missing": [name for name in WANTED if name not in present],
        "rows": summarize_long(rows) if fmt == "ncu_long" else summarize_wide(header, rows),
        "complete": bool(rows) and short_rows == 0 and "Kernel Name" in header,
        "truncated_rows": short_rows,
        "note": "Missing metrics stay null. Occupancy is not treated as a performance proxy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} format={fmt}")
    if not summary["complete"]:
        print(f"incomplete export: {len(rows)} kernel rows, {short_rows} truncated", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

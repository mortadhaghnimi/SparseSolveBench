#!/usr/bin/env python3
"""Summarize exported Nsight Compute CSV files.

Supported inputs:
- default ncu --csv long format with Metric Name / Metric Value rows
- ncu --csv --page raw wide format with a units row

Missing metrics stay null. Preamble lines such as ==PROF== are ignored.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

WANTED = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "l1tex__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "smsp__warps_elapsed.avg",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_memory_dependency_per_issue_active.ratio",
    "gpu__time_duration.sum",
    "Duration",
    "Memory Throughput",
    "Achieved Occupancy",
)


def clean_number(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    return text if text else None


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


def read_rows(path: Path) -> tuple[str, list[str], list[dict[str, str]]]:
    raw = path.read_text(encoding="utf-8-sig")
    body = strip_preamble(raw)
    reader = csv.reader(io.StringIO(body))
    records = [row for row in reader if any(cell.strip() for cell in row)]
    if not records:
        return "empty", [], []
    header = [cell.strip() for cell in records[0]]
    data_records = records[1:]
    # ncu --csv --page raw writes a units row after the header. Kernel Name is empty there.
    if data_records and "Kernel Name" in header and "Metric Name" not in header:
        units = [cell.strip() for cell in data_records[0]]
        kernel_index = header.index("Kernel Name")
        kernel_cell = units[kernel_index] if kernel_index < len(units) else ""
        if not kernel_cell:
            data_records = data_records[1:]
    rows = []
    for record in data_records:
        padded = record + [""] * (len(header) - len(record))
        rows.append({header[i]: padded[i] for i in range(len(header))})
    if "Metric Name" in header and "Metric Value" in header:
        return "ncu_long", header, rows
    return "ncu_raw_or_wide", header, rows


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
    fmt, header, rows = read_rows(args.csv)
    present = present_metrics(fmt, header, rows)
    summary = {
        "source": str(args.csv),
        "format": fmt,
        "columns_present": present,
        "columns_missing": [name for name in WANTED if name not in present],
        "rows": summarize_long(rows) if fmt == "ncu_long" else summarize_wide(header, rows),
        "note": "Missing metrics stay null. Occupancy is not treated as a performance proxy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} format={fmt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

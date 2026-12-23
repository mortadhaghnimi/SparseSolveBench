#!/usr/bin/env python3
"""Discover Nsight Compute metrics on the installed tool.

Metric names vary by GPU and Nsight version. This script records the query
output and does not collect a kernel report.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

CANDIDATES = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "l1tex__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "smsp__warps_elapsed.avg",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_memory_dependency_per_issue_active.ratio",
    "gpu__time_duration.sum",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ncu = shutil.which("ncu")
    report: dict[str, object] = {"ncu": ncu, "candidates": list(CANDIDATES)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if ncu is None:
        report["status"] = "skipped"
        report["reason"] = "ncu was not found"
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 77

    version = subprocess.run([ncu, "--version"], check=False, capture_output=True, text=True)
    query = subprocess.run(
        [ncu, "--query-metrics"], check=False, capture_output=True, text=True
    )
    text = query.stdout + query.stderr
    report["status"] = "queried" if query.returncode == 0 else "query_failed"
    report["ncu_version"] = (version.stdout or version.stderr).strip()
    report["query_exit_code"] = query.returncode
    report["candidates_present"] = [name for name in CANDIDATES if name in text]
    report["candidates_missing"] = [name for name in CANDIDATES if name not in text]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raw = args.output.with_suffix(".txt")
    raw.write_text(text, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if query.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

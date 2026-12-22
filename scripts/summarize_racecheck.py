#!/usr/bin/env python3
"""Summarize a Compute Sanitizer racecheck log without suppressing hazards.

The script reports displayed hazards, errors, and warnings from the raw log.
It does not classify vendor-library reports as false positives.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SUMMARY_RE = re.compile(
    r"RACECHECK SUMMARY:\s*(\d+)\s+hazards displayed\s+\((\d+)\s+errors,\s+(\d+)\s+warnings\)",
    re.IGNORECASE,
)
SUMMARY_RE_COMPACT = re.compile(
    r"RACECHECKSUMMARY:\s*(\d+)\s+hazards displayed\s+\((\d+)\s+errors,\s+(\d+)\s+warnings\)",
    re.IGNORECASE,
)
KERNEL_RE = re.compile(r"(cusparse::[^\s(]+|spmv_[A-Za-z0-9_]+|generated_spmv_[A-Za-z0-9_]+)")


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    summary = None
    for pattern in (SUMMARY_RE_COMPACT, SUMMARY_RE):
        match = pattern.search(text)
        if match:
            summary = {
                "hazards_displayed": int(match.group(1)),
                "errors": int(match.group(2)),
                "warnings": int(match.group(3)),
            }
            break
    kernels = sorted(set(KERNEL_RE.findall(text)))
    race_lines = [
        line.strip()
        for line in text.splitlines()
        if "Race reported" in line or "hazards]" in line
    ]
    return {
        "log": str(path),
        "summary_found": summary is not None,
        "hazards_displayed": None if summary is None else summary["hazards_displayed"],
        "errors": None if summary is None else summary["errors"],
        "warnings": None if summary is None else summary["warnings"],
        "kernels_mentioned": kernels,
        "race_report_lines": len(race_lines),
        "mentions_cusparse": any(name.startswith("cusparse::") for name in kernels),
        "mentions_custom_kernel": any(
            name.startswith("spmv_") or name.startswith("generated_spmv_") for name in kernels
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    reports = []
    for raw in args.log:
        path = Path(raw)
        if not path.is_file():
            raise SystemExit(f"racecheck log not found: {path}")
        reports.append(parse_log(path))

    payload = {
        "note": (
            "Counts come from the raw Compute Sanitizer logs. Hazards are not "
            "suppressed, and cuSPARSE warnings are not treated as false positives."
        ),
        "reports": reports,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for report in reports:
        print(
            f"{report['log']}: hazards={report['hazards_displayed']} "
            f"errors={report['errors']} warnings={report['warnings']} "
            f"cusparse={report['mentions_cusparse']} custom={report['mentions_custom_kernel']}"
        )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

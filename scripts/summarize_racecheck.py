#!/usr/bin/env python3
"""Summarize a Compute Sanitizer racecheck log without suppressing hazards.

The script reports displayed hazards, errors, and warnings from the raw log.
It accepts both "RACECHECK SUMMARY" and "RACECHECKSUMMARY", and both singular
and plural error/warning labels. It does not classify vendor-library reports as
false positives.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SUMMARY_RE = re.compile(
    r"RACECHECK\s*SUMMARY:\s*(\d+)\s+hazards displayed\s+"
    r"\((\d+)\s+errors?,\s+(\d+)\s+warnings?\)",
    re.IGNORECASE,
)
KERNEL_RE = re.compile(r"(cusparse::[^\s(]+|spmv_[A-Za-z0-9_]+|generated_spmv_[A-Za-z0-9_]+)")


def read_exitcode(path: Path) -> int | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    return int(text)


def sibling_exitcode_path(log_path: Path) -> Path:
    name = log_path.name
    if name.endswith(".log"):
        return log_path.with_name(name[: -len(".log")] + ".exitcode")
    return Path(str(log_path) + ".exitcode")


def parse_log(path: Path, exitcode_path: Path | None = None) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = SUMMARY_RE.search(text)
    summary = None
    if match:
        summary = {
            "hazards_displayed": int(match.group(1)),
            "errors": int(match.group(2)),
            "warnings": int(match.group(3)),
            "summary_line": match.group(0).strip(),
        }
    kernels = sorted(set(KERNEL_RE.findall(text)))
    race_lines = [
        line.strip()
        for line in text.splitlines()
        if "Race reported" in line or "hazards]" in line
    ]
    if exitcode_path is None:
        exitcode_path = sibling_exitcode_path(path)
    return {
        "log": str(path),
        "exitcode_file": str(exitcode_path) if exitcode_path.is_file() else None,
        "exitcode": read_exitcode(exitcode_path),
        "summary_found": summary is not None,
        "summary_line": None if summary is None else summary["summary_line"],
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
    parser.add_argument("--exitcode", action="append", default=[])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.exitcode and len(args.exitcode) != len(args.log):
        raise SystemExit("provide one --exitcode for each --log, or omit --exitcode")

    reports = []
    for index, raw in enumerate(args.log):
        path = Path(raw)
        if not path.is_file():
            raise SystemExit(f"racecheck log not found: {path}")
        exitcode_path = Path(args.exitcode[index]) if args.exitcode else None
        reports.append(parse_log(path, exitcode_path))

    payload = {
        "note": (
            "Counts come from the raw Compute Sanitizer logs. Hazards are not "
            "suppressed, original exit codes are preserved, and cuSPARSE warnings "
            "are not treated as false positives."
        ),
        "reports": reports,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    missing = False
    for report in reports:
        print(
            f"{report['log']}: hazards={report['hazards_displayed']} "
            f"errors={report['errors']} warnings={report['warnings']} "
            f"exitcode={report['exitcode']} "
            f"cusparse={report['mentions_cusparse']} custom={report['mentions_custom_kernel']}"
        )
        if not report["summary_found"]:
            missing = True
            print(f"error: no racecheck summary found in {report['log']}")
    print(f"wrote {output}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

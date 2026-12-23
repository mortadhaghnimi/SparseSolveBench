#!/usr/bin/env python3
"""Discover which Nsight Compute metrics the installed tool can collect.

``ncu --query-metrics`` lists base names such as ``dram__bytes``. ``ncu --metrics``
needs a full name such as ``dram__bytes.sum``. Launch attributes such as
``launch__registers_per_thread`` are in a separate collection. This script runs the
three queries and classifies every candidate:

  available            the full name is listed for this chip
  unsupported_suffix   the base metric exists, but not with this suffix
  unavailable          the base metric is not listed for this chip
  unverified           a query failed, so availability is unknown

It does not collect a kernel report and never substitutes a value for a metric
that is not available.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from ncu_metrics import CANDIDATES, base_name, is_launch_attribute

# "name   Counter   byte   description". Wrapped descriptions start with spaces.
METRIC_LINE = re.compile(r"^(?P<name>[A-Za-z]\w*(?:\.\w+)*__\w+(?:\.\w+)*)\s+(?:Counter|Ratio|Throughput)\b")


def parse_metric_names(text: str) -> list[str]:
    """Names from the first column of an ``ncu --query-metrics`` table."""
    names = []
    for line in text.splitlines():
        match = METRIC_LINE.match(line)
        if match:
            names.append(match.group("name"))
    return names


def classify(
    candidates: tuple[str, ...] | list[str],
    base: set[str] | None,
    suffixed: set[str] | None,
    launch: set[str] | None,
) -> dict[str, str]:
    """Status per candidate. ``None`` means that the query failed."""
    status = {}
    for name in candidates:
        if is_launch_attribute(name):
            if launch is None:
                status[name] = "unverified"
            else:
                status[name] = "available" if name in launch else "unavailable"
        elif base is None:
            status[name] = "unverified"
        elif base_name(name) not in base:
            status[name] = "unavailable"
        elif suffixed is None:
            status[name] = "unverified"
        else:
            status[name] = "available" if name in suffixed else "unsupported_suffix"
    return status


def run_query(ncu: str, args: list[str]) -> tuple[int, str, set[str] | None]:
    completed = subprocess.run([ncu, *args], check=False, capture_output=True, text=True)
    text = completed.stdout + completed.stderr
    names = set(parse_metric_names(text))
    # An empty table is a failed query, not a chip without metrics.
    return completed.returncode, text, names if completed.returncode == 0 and names else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chips", help="Query this chip, e.g. gh100, instead of the local GPU")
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

    chips = ["--chips", args.chips] if args.chips else []
    version = subprocess.run([ncu, "--version"], check=False, capture_output=True, text=True)
    base_code, base_text, base = run_query(ncu, ["--query-metrics", *chips])
    launch_code, launch_text, launch = run_query(
        ncu, ["--query-metrics-collection", "launch", *chips]
    )
    wanted = sorted(
        {base_name(name) for name in CANDIDATES if not is_launch_attribute(name)} & (base or set())
    )
    suffix_code, suffix_text, suffixed = None, "", None
    if wanted:
        suffix_code, suffix_text, suffixed = run_query(
            ncu, ["--query-metrics-mode", "suffix", "--metrics", ",".join(wanted), *chips]
        )

    status = classify(CANDIDATES, base, suffixed, launch)
    complete = base is not None and suffixed is not None and launch is not None
    available = [name for name in CANDIDATES if status[name] == "available"]
    report["status"] = "queried" if complete else "query_failed"
    report["ncu_version"] = (version.stdout or version.stderr).strip()
    report["chips"] = args.chips or "local device"
    report["query_exit_codes"] = {
        "base": base_code,
        "suffix": suffix_code,
        "launch": launch_code,
    }
    report["base_metrics_listed"] = len(base) if base is not None else None
    report["candidate_status"] = status
    report["candidates_present"] = available
    report["candidates_missing"] = [
        name for name in CANDIDATES if status[name] in {"unavailable", "unsupported_suffix"}
    ]
    report["candidates_unverified"] = [
        name for name in CANDIDATES if status[name] == "unverified"
    ]
    report["ncu_metrics_argument"] = ",".join(available)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".txt").write_text(base_text, encoding="utf-8")
    args.output.with_suffix(".suffix.txt").write_text(suffix_text, encoding="utf-8")
    args.output.with_suffix(".launch.txt").write_text(launch_text, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())

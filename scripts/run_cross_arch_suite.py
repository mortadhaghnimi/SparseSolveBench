#!/usr/bin/env python3
"""Run the cross-architecture SpMV suite from data/experiments/cross_arch_suite.json.

Each case writes a unique CSV and sidecar. Optional public matrices are skipped
when the Matrix Market file is missing. This script does not invent measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = ROOT / "data" / "experiments" / "cross_arch_suite.json"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_suite(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def git_text(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def matrix_path_from_args(args: list[str]) -> Path | None:
    if "--matrix" in args:
        return ROOT / args[args.index("--matrix") + 1]
    if "--bcsstk14" in args:
        return ROOT / "data" / "matrices" / "bcsstk14.mtx"
    return None


def cases_for_split(suite: dict, split: str) -> list[dict]:
    if split == "all":
        return list(suite["tuning"]) + list(suite["heldout"])
    if split not in {"tuning", "heldout"}:
        raise SystemExit("split must be tuning, heldout, or all")
    return list(suite[split])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, help="Path to spmv_benchmark")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu-label", default="unspecified")
    parser.add_argument("--split", default="all", choices=["all", "tuning", "heldout"])
    parser.add_argument("--runs", type=int, default=0, help="Independent runs; 0 uses suite default")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--precision", default="")
    parser.add_argument("--impl", default="")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 uses the frozen suite value")
    parser.add_argument("--require-optional", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    suite = load_suite(Path(args.suite))
    protocol = suite["protocol"]
    runs = args.runs if args.runs > 0 else int(protocol["independent_runs"])
    warmup = args.warmup if args.warmup > 0 else int(protocol["warmup"])
    repeats = args.repeats if args.repeats > 0 else int(protocol["repeats"])
    precision = args.precision or protocol["precision"]
    impl = args.impl or protocol["impl"]
    threads = args.threads if args.threads > 0 else int(protocol.get("cpu_threads", 0))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dirty = git_text(["status", "--porcelain"])
    manifest = {
        "suite": suite["name"],
        "gpu_label": args.gpu_label,
        "split": args.split,
        "timestamp_utc": utc_stamp(),
        "git_commit": git_text(["rev-parse", "HEAD"]),
        "git_worktree": "dirty" if dirty not in {"", "unknown"} else dirty or "clean",
        "warmup": warmup,
        "repeats": repeats,
        "precision": precision,
        "impl": impl,
        "cpu_threads": threads,
        "timing_scopes": protocol.get("timing_scopes", []),
        "independent_runs": runs,
        "cases": [],
        "skipped": [],
    }

    cases = cases_for_split(suite, args.split)
    for run_index in range(1, runs + 1):
        run_id = f"{args.gpu_label}_run{run_index}_{utc_stamp()}"
        run_dir = output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            matrix_path = matrix_path_from_args(case["args"])
            if matrix_path is not None and not matrix_path.is_file():
                record = {
                    "run_id": run_id,
                    "id": case["id"],
                    "reason": f"missing matrix file {matrix_path}",
                }
                manifest["skipped"].append(record)
                if case.get("optional") and not args.require_optional:
                    print(f"skip {case['id']}: missing {matrix_path}")
                    continue
                raise SystemExit(f"required matrix missing: {matrix_path}")

            csv_path = run_dir / f"{case['id']}.csv"
            command = [
                args.benchmark,
                *case["args"],
                "--precision",
                precision,
                "--impl",
                impl,
                "--warmup",
                str(warmup),
                "--repeats",
                str(repeats),
                "--run-id",
                run_id,
                "--suite-role",
                case["suite_role"],
                "--csv",
                str(csv_path),
            ]
            if threads > 0:
                command.extend(["--threads", str(threads)])
            print(" ".join(command))
            if not args.dry_run:
                subprocess.check_call(command)
            manifest["cases"].append(
                {
                    "run_id": run_id,
                    "id": case["id"],
                    "suite_role": case["suite_role"],
                    "csv": str(csv_path),
                    "sidecar": str(csv_path) + ".meta.json",
                }
            )

    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

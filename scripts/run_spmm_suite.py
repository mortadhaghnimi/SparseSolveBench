#!/usr/bin/env python3
"""Run spmm_benchmark over the cases and spmm_protocol of a suite file.

Each case and independent run writes one CSV and one .meta.jsonl file. Within a case,
every implementation uses the same CSR arrays and the same dense input.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from run_cross_arch_suite import ROOT, cases_for_split, git_text, load_suite, utc_stamp

DEFAULT_SUITE = ROOT / "data" / "experiments" / "suitesparse_suite.json"


def build_command(benchmark: str, case: dict, protocol: dict, run_id: str, csv: Path) -> list[str]:
    return [
        benchmark,
        *case["args"],
        "--width", ",".join(str(width) for width in protocol["widths"]),
        "--precision", protocol["precision"],
        "--impl", ",".join(protocol["impl"]),
        "--threads", str(protocol["cpu_threads"]),
        "--warmup", str(protocol["warmup"]),
        "--repeats", str(protocol["repeats"]),
        "--run-id", run_id,
        "--csv", str(csv),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, help="Path to spmm_benchmark")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-label", default="unspecified")
    parser.add_argument("--split", default="all", choices=["all", "tuning", "heldout"])
    parser.add_argument("--runs", type=int, default=0, help="Independent runs; 0 uses the suite")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    suite = load_suite(args.suite)
    protocol = suite["spmm_protocol"]
    runs = args.runs or int(protocol["independent_runs"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "run_manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} exists; refusing to mix results")

    dirty = git_text(["status", "--porcelain"])
    manifest = {
        "suite": suite["name"],
        "gpu_label": args.gpu_label,
        "split": args.split,
        "timestamp_utc": utc_stamp(),
        "git_commit": git_text(["rev-parse", "HEAD"]),
        "git_worktree": "unknown" if dirty == "unknown" else "dirty" if dirty else "clean",
        "protocol": protocol,
        "independent_runs": runs,
        "cases": [],
        "failures": [],
    }
    for run in range(1, runs + 1):
        run_id = f"{args.gpu_label}_run{run}"
        run_dir = args.output_dir / run_id
        run_dir.mkdir(exist_ok=True)
        for case in cases_for_split(suite, args.split):
            csv = run_dir / f"{case['id']}.csv"
            command = build_command(args.benchmark, case, protocol, run_id, csv)
            print(" ".join(command), flush=True)
            code = 0 if args.dry_run else subprocess.run(command, cwd=ROOT, check=False).returncode
            record = {
                "run_id": run_id,
                "id": case["id"],
                "suite_role": case["suite_role"],
                "csv": csv.relative_to(args.output_dir).as_posix(),
                "exit_code": code,
            }
            manifest["cases"].append(record)
            if code != 0:
                manifest["failures"].append(record)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    return 1 if manifest["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

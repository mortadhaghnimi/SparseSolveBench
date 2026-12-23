#!/usr/bin/env python3
"""Compile a CSR SpMV probe under verified nvcc flags.

This study is separate from schedule experiments. It keeps a 3x3 smoke case and
adds Poisson n=16 and n=32 measurements with warmups, repeated CUDA events, and
correctness checks. It does not invent timings when compilation or execution is
unavailable.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from query_cuda_compiler_flags import flag_mentioned

ROOT = Path(__file__).resolve().parents[1]
QUERY = ROOT / "scripts" / "query_cuda_compiler_flags.py"
PROBE = ROOT / "scripts" / "compiler_opt_probe.cu"
PTXAS = ROOT / "scripts" / "summarize_ptxas.py"

# nvcc -O / --optimize sets host-code optimization.
# Device optimization is controlled by ptxas, passed with -Xptxas.
# --maxrregcount limits device registers. These cases keep host flags fixed
# except when the case is explicitly a host-optimization experiment.
FLAG_SETS = [
    {
        "name": "host_nvcc_O3",
        "role": "host",
        "nvcc": ["-O3"],
        "host": ["-O3"],
    },
    {
        "name": "host_nvcc_O2",
        "role": "host",
        "nvcc": ["-O2"],
        "host": ["-O3"],
    },
    {
        "name": "host_nvcc_O0",
        "role": "host",
        "nvcc": ["-O0"],
        "host": ["-O3"],
    },
    {
        "name": "host_xcompiler_O2",
        "role": "host",
        "nvcc": ["-O3"],
        "host": ["-O2"],
    },
    {
        "name": "device_ptxas_O3",
        "role": "device",
        "nvcc": ["-O3", "-Xptxas=-O3"],
        "host": ["-O3"],
    },
    {
        "name": "device_ptxas_O0",
        "role": "device",
        "nvcc": ["-O3", "-Xptxas=-O0"],
        "host": ["-O3"],
    },
    {
        "name": "device_maxrregcount_32",
        "role": "device",
        "nvcc": ["-O3", "--maxrregcount=32"],
        "host": ["-O3"],
    },
]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def gpu_identity() -> dict[str, str]:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return {"available": "false", "reason": "nvidia-smi not found"}
    completed = run(
        [
            smi,
            "--query-gpu=name,compute_cap,driver_version",
            "--format=csv,noheader",
        ]
    )
    if completed.returncode != 0:
        return {"available": "false", "reason": completed.stderr.strip()}
    name, compute_cap, driver = [part.strip() for part in completed.stdout.split(",")]
    return {
        "available": "true",
        "name": name,
        "compute_capability": compute_cap,
        "driver_version": driver,
    }


def binary_path(output_dir: Path, name: str) -> Path:
    candidate = output_dir / name
    exe = output_dir / f"{name}.exe"
    if exe.is_file():
        return exe
    return candidate


def parse_probe_stdout(text: str) -> list[dict[str, str]]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("case="):
            continue
        item = {}
        for token in line.split():
            key, _, value = token.partition("=")
            item[key] = value
        rows.append(item)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arch", default="75")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++") or shutil.which("cl")
    manifest: dict[str, object] = {
        "status": "pending",
        "nvcc": nvcc,
        "arch": args.arch,
        "host_compiler": host,
        "gpu": gpu_identity(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": [],
        "note": (
            "Compiler-flag experiments are separate from SpMV schedule experiments. "
            "nvcc -O optimizes host code. Device optimization uses -Xptxas. "
            "Host-flag timing differences are not GPU kernel speedups."
        ),
        "probe": str(PROBE),
        "measurements": ["smoke_3x3", "poisson16", "poisson32"],
    }
    if nvcc is None:
        manifest["status"] = "skipped"
        manifest["reason"] = "nvcc was not found"
        (args.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(manifest, indent=2))
        return 77

    query_path = args.output_dir / "compiler_flags.json"
    query = run([sys.executable, str(QUERY), "--output", str(query_path)])
    help_text = run([nvcc, "--help"]).stdout
    version = run([nvcc, "--version"])
    host_version = run([host, "--version"]) if host else None
    manifest["nvcc_version"] = version.stdout.strip() or version.stderr.strip()
    manifest["host_compiler_version"] = (
        (host_version.stdout or host_version.stderr).splitlines()[0]
        if host_version and (host_version.stdout or host_version.stderr)
        else None
    )
    manifest["flag_query_exit_code"] = query.returncode
    manifest["unroll_token_in_nvcc_help"] = "unroll" in help_text.lower()

    include_args = [
        f"-I{ROOT / 'cpp' / 'include'}",
        f"-I{ROOT / 'cpp' / 'cuda' / 'src'}",
    ]
    failed = False
    for case in FLAG_SETS:
        missing = [flag for flag in case["nvcc"] if not flag_mentioned(flag, help_text)]
        binary = args.output_dir / case["name"]
        log = args.output_dir / f"{case['name']}.ptxas.txt"
        entry: dict[str, object] = {
            "name": case["name"],
            "role": case["role"],
            "nvcc_flags": case["nvcc"],
            "host_flags": case["host"],
        }
        if missing:
            entry["status"] = "skipped"
            entry["reason"] = "flag not mentioned in nvcc --help: " + ", ".join(missing)
            manifest["cases"].append(entry)
            continue
        cmd = [
            nvcc,
            f"-arch=sm_{args.arch}",
            *case["nvcc"],
            "-Xptxas=-v",
            "-Xcompiler",
            ",".join(case["host"]),
            *include_args,
            "-o",
            str(binary),
            str(PROBE),
        ]
        compiled = run(cmd)
        ptxas_text = compiled.stdout + compiled.stderr
        log.write_text(ptxas_text, encoding="utf-8")
        entry["command"] = cmd
        entry["compile_exit_code"] = compiled.returncode
        entry["ptxas_log"] = str(log)
        entry["ptxas_output"] = ptxas_text
        entry["run_exit_code"] = None
        if compiled.returncode == 0:
            ran = run(
                [
                    str(binary_path(args.output_dir, case["name"])),
                    "--warmup",
                    str(args.warmup),
                    "--repeats",
                    str(args.repeats),
                ]
            )
            entry["run_exit_code"] = ran.returncode
            entry["run_stdout"] = ran.stdout.strip()
            entry["run_stderr"] = ran.stderr.strip()
            entry["measurements"] = parse_probe_stdout(ran.stdout)
            if ran.returncode == 0 and entry["measurements"]:
                entry["status"] = "ran"
            else:
                entry["status"] = "run_failed"
                failed = True
        else:
            entry["status"] = "compile_failed"
            failed = True
        manifest["cases"].append(entry)

    summary = args.output_dir / "ptxas_summary.json"
    run(
        [
            sys.executable,
            str(PTXAS),
            "--input-dir",
            str(args.output_dir),
            "--output",
            str(summary),
        ]
    )
    manifest["ptxas_summary"] = str(summary)
    if not any(case["status"] == "ran" for case in manifest["cases"]):
        # A study that measured nothing must not look like a finished one.
        failed = True
        manifest["status"] = "no_cases_ran"
    else:
        manifest["status"] = "completed_with_failures" if failed else "completed"
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

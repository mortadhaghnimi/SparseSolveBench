#!/usr/bin/env python3
"""Query the installed CUDA toolkit for compiler flags used by the study."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

CANDIDATE_NVCC_FLAGS = [
    "-O0",
    "-O1",
    "-O2",
    "-O3",
    "-Xptxas=-O0",
    "-Xptxas=-O1",
    "-Xptxas=-O2",
    "-Xptxas=-O3",
    "--use_fast_math",
    "-Xptxas=-v",
    "-Xcompiler=-O2",
    "-Xcompiler=-O3",
    "--maxrregcount=32",
    "--maxrregcount=64",
    "--extra-device-vectorization",
]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def compiler_version(binary: str | None) -> str | None:
    if binary is None:
        return None
    completed = run([binary, "--version"])
    text = (completed.stdout or completed.stderr).strip()
    return text.splitlines()[0] if text else None


def flag_mentioned(flag: str, help_text: str) -> bool:
    token = flag.split("=")[0]
    # nvcc --help lists the optimization option once, as "--optimize <level> (-O)",
    # and never spells out -O0..-O3.
    if re.fullmatch(r"-O\d", token):
        return "(-O)" in help_text
    return token in help_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++") or shutil.which("cl")
    report: dict[str, object] = {
        "nvcc": nvcc,
        "host_compiler": host,
        "host_compiler_version": compiler_version(host),
        "flags": [],
        "unroll_token_in_nvcc_help": False,
    }
    if nvcc is None:
        report["status"] = "skipped"
        report["reason"] = "nvcc was not found; CUDA toolkit flags were not queried"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 77

    version = run([nvcc, "--version"])
    report["nvcc_version"] = version.stdout.strip() or version.stderr.strip()
    help_text = run([nvcc, "--help"]).stdout
    report["unroll_token_in_nvcc_help"] = "unroll" in help_text.lower()
    accepted = []
    for flag in CANDIDATE_NVCC_FLAGS:
        # Presence in --help is not proof that a flag works, but absence is a
        # reason not to use it. The compile study still records actual nvcc exit
        # codes for every attempted flag set.
        accepted.append(
            {
                "flag": flag,
                "mentioned_in_nvcc_help": flag_mentioned(flag, help_text),
            }
        )
    report["status"] = "queried"
    report["flags"] = accepted
    report["note"] = (
        "NVIDIA documents nvcc -O/--optimize as host-code optimization. "
        "Device optimization is controlled by ptxas, passed with -Xptxas. "
        "ptxas --opt-level/-O defaults to 3. -Xcompiler passes extra host "
        "compiler flags. --maxrregcount limits device registers. A missing "
        "unroll token means this study does not invent a dedicated unroll flag."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Emit or check the DSL-compiled CSR SpMV kernel header."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compiler"))

from sparse_compiler.__main__ import emit_library  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(ROOT / "cpp" / "cuda" / "src" / "dsl_generated_spmv.cuh"),
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    return emit_library(Path(args.output), args.check)


if __name__ == "__main__":
    raise SystemExit(main())

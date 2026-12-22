#!/usr/bin/env python3
"""Characterize a Matrix Market file or a named synthetic generator.

This script reports structure only. It does not measure performance.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def parse_matrix_market(path: Path) -> tuple[int, int, list[int]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"empty Matrix Market file: {path}")
    header = lines[0].strip().lower().split()
    if len(header) < 5 or header[0] != "%%matrixmarket":
        raise ValueError(f"missing Matrix Market banner in {path}")
    symmetry = header[4]
    expand = symmetry != "general"
    nrows = ncols = stored = None
    entries: list[tuple[int, int]] = []
    for raw in lines[1:]:
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if nrows is None:
            nrows, ncols, stored = (int(parts[0]), int(parts[1]), int(parts[2]))
            continue
        row = int(parts[0]) - 1
        col = int(parts[1]) - 1
        entries.append((row, col))
        if expand and row != col:
            entries.append((col, row))
    if nrows is None or stored is None:
        raise ValueError(f"missing size line in {path}")
    if len([1 for raw in lines if raw.strip() and not raw.strip().startswith("%")]) < stored + 1:
        raise ValueError(f"truncated Matrix Market file: {path}")

    rows: dict[tuple[int, int], None] = {}
    for row, col in entries:
        rows[(row, col)] = None
    lengths = [0] * nrows
    for row, _col in rows:
        lengths[row] += 1
    return nrows, ncols, lengths


def percentile(sorted_values: list[int], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = p * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def characterize_lengths(nrows: int, ncols: int, lengths: list[int]) -> dict:
    nnz = sum(lengths)
    empty = sum(1 for length in lengths if length == 0)
    ordered = sorted(lengths)
    mean = (nnz / nrows) if nrows else 0.0
    stddev = statistics.stdev(lengths) if nrows > 1 else 0.0
    return {
        "nrows": nrows,
        "ncols": ncols,
        "nnz": nnz,
        "mean_nnz_per_row": mean,
        "median_nnz_per_row": percentile(ordered, 0.5),
        "p25_nnz_per_row": percentile(ordered, 0.25),
        "p75_nnz_per_row": percentile(ordered, 0.75),
        "min_nnz_per_row": min(lengths) if lengths else 0,
        "max_nnz_per_row": max(lengths) if lengths else 0,
        "stddev_nnz_per_row": stddev,
        "empty_row_fraction": (empty / nrows) if nrows else 0.0,
        "rows_len_1_to_8": sum(1 for length in lengths if 1 <= length <= 8),
        "rows_len_9_to_32": sum(1 for length in lengths if 9 <= length <= 32),
        "rows_len_gt_32": sum(1 for length in lengths if length > 32),
        "row_length_cv": (stddev / mean) if mean > 0.0 else 0.0,
    }


def poisson_lengths(grid_n: int) -> tuple[int, int, list[int]]:
    n = grid_n * grid_n
    lengths = []
    for i in range(grid_n):
        for j in range(grid_n):
            length = 1
            if i > 0:
                length += 1
            if i + 1 < grid_n:
                length += 1
            if j > 0:
                length += 1
            if j + 1 < grid_n:
                length += 1
            lengths.append(length)
    return n, n, lengths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", help="Matrix Market file")
    parser.add_argument("--poisson", type=int, help="Synthetic 2D Poisson grid size")
    parser.add_argument("--json", action="store_true", help="Write JSON instead of text")
    args = parser.parse_args()
    if bool(args.matrix) == bool(args.poisson):
        raise SystemExit("provide exactly one of --matrix or --poisson")

    if args.poisson is not None:
        if args.poisson < 1:
            raise SystemExit("poisson grid size must be >= 1")
        nrows, ncols, lengths = poisson_lengths(args.poisson)
        name = f"poisson2d_n{args.poisson}"
    else:
        path = Path(args.matrix)
        nrows, ncols, lengths = parse_matrix_market(path)
        name = path.name

    report = characterize_lengths(nrows, ncols, lengths)
    report["name"] = name
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6g}")
            else:
                print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

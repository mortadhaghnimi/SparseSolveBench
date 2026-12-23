#!/usr/bin/env python3
"""cuTile CSR SpMV using gather for the irregular x[col] loads.

This is a sparse kernel: each tile owns a contiguous slice of CSR nonzeros from
one row, gathers x at those column indices, multiplies by the CSR values, and
reduces the tile. It is not a dense GEMV.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

try:
    import cuda.tile as ct
except ImportError:
    ct = None

ROOT = Path(__file__).resolve().parents[2]


def cpu_csr_spmv(row_offsets, col_indices, values, x):
    y = np.zeros(row_offsets.shape[0] - 1, dtype=values.dtype)
    for i in range(y.shape[0]):
        start = int(row_offsets[i])
        end = int(row_offsets[i + 1])
        acc = values.dtype.type(0)
        for k in range(start, end):
            acc = acc + values[k] * x[col_indices[k]]
        y[i] = acc
    return y


def poisson_csr(n: int, dtype):
    rows = []
    cols = []
    vals = []
    for i in range(n):
        for j in range(n):
            r = i * n + j
            if i > 0:
                rows.append(r)
                cols.append(r - n)
                vals.append(-1.0)
            if j > 0:
                rows.append(r)
                cols.append(r - 1)
                vals.append(-1.0)
            rows.append(r)
            cols.append(r)
            vals.append(4.0)
            if j + 1 < n:
                rows.append(r)
                cols.append(r + 1)
                vals.append(-1.0)
            if i + 1 < n:
                rows.append(r)
                cols.append(r + n)
                vals.append(-1.0)
    nrows = n * n
    order = np.argsort(np.asarray(rows), kind="stable")
    cols = np.asarray(cols, dtype=np.int32)[order]
    vals = np.asarray(vals, dtype=dtype)[order]
    counts = np.bincount(np.asarray(rows, dtype=np.int32)[order], minlength=nrows)
    offsets = np.zeros(nrows + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts)
    return offsets, cols, vals


def run_cutile(row_offsets, col_indices, values, x, tile_size: int):
    if ct is None or cp is None:
        raise RuntimeError("cuda.tile or cupy is not installed")

    @ct.kernel
    def csr_row_tile_spmv(offsets, cols, vals, x_vec, y_vec, tile: ct.Constant[int]):
        row = ct.bid(0)
        start = ct.gather(offsets, row)
        end = ct.gather(offsets, row + 1)
        lane = ct.arange(tile, dtype=ct.int32)
        acc = ct.zeros((tile,), dtype=vals.dtype)
        k = start
        while k < end:
            idx = k + lane
            mask = idx < end
            col = ct.gather(cols, idx, mask=mask, padding_value=0)
            aval = ct.gather(vals, idx, mask=mask, padding_value=0)
            xval = ct.gather(x_vec, col, mask=mask, padding_value=0)
            acc = acc + aval * xval
            k = k + tile
        total = ct.sum(acc)
        ct.scatter(y_vec, row, total)

    offsets_d = cp.asarray(row_offsets)
    cols_d = cp.asarray(col_indices)
    vals_d = cp.asarray(values)
    x_d = cp.asarray(x)
    y_d = cp.zeros(row_offsets.shape[0] - 1, dtype=values.dtype)
    grid = (int(y_d.shape[0]), 1, 1)
    ct.launch(
        cp.cuda.get_current_stream(),
        grid,
        csr_row_tile_spmv,
        (offsets_d, cols_d, vals_d, x_d, y_d, tile_size),
    )
    cp.cuda.get_current_stream().synchronize()
    return cp.asnumpy(y_d)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poisson", type=int, default=8)
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument("--tile", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.tile <= 0 or args.tile & (args.tile - 1):
        print("tile size must be a positive power of two", file=sys.stderr)
        return 1

    if args.poisson < 1:
        print("--poisson must be >= 1", file=sys.stderr)
        return 1
    if ct is None or cp is None:
        missing = []
        if ct is None:
            missing.append("cuda.tile")
        if cp is None:
            missing.append("cupy")
        print("SKIPPED: missing optional dependencies: " + ", ".join(missing))
        return 77

    dtype = np.float32 if args.precision == "fp32" else np.float64
    offsets, cols, vals = poisson_csr(args.poisson, dtype)
    rng = np.random.default_rng(20261221)
    x = rng.random(offsets.shape[0] - 1, dtype=dtype)
    reference = cpu_csr_spmv(offsets, cols, vals, x)

    try:
        y = run_cutile(offsets, cols, vals, x, args.tile)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: cuTile compilation or execution failed: {exc}", file=sys.stderr)
        return 1

    atol = 1e-4 if dtype == np.float32 else 1e-10
    rtol = 5e-4 if dtype == np.float32 else 1e-8
    max_abs = float(np.max(np.abs(y - reference)))
    ok = bool(np.allclose(y, reference, atol=atol, rtol=rtol))
    try:
        for _ in range(args.warmup):
            run_cutile(offsets, cols, vals, x, args.tile)
        samples = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            run_cutile(offsets, cols, vals, x, args.tile)
            samples.append((time.perf_counter() - t0) * 1000.0)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: cuTile compilation or execution failed: {exc}", file=sys.stderr)
        return 1
    samples.sort()
    median = samples[len(samples) // 2]
    result = {
        "kernel": "cutile_csr_row_tile_spmv",
        "precision": args.precision,
        "poisson_n": args.poisson,
        "tile": args.tile,
        "correctness_passed": ok,
        "max_abs_error": max_abs,
        "timing_scope": "host_wall_including_python_launch_and_sync",
        "median_ms": median,
        "samples_ms": samples,
        "note": "This timing is not comparable to CUDA kernel_event measurements.",
    }
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

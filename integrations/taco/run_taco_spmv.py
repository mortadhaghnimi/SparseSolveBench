#!/usr/bin/env python3
"""Optional TACO CSR SpMV integration.

TACO is not a pip dependency of this repository. The real pytaco module is built
from https://github.com/tensor-compiler/taco with -DPYTHON=ON. If pytaco is
missing, this script exits 77. Compilation, execution, and numerical failures
exit 1.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def cpu_spmv(nrows, offsets, cols, values, x):
    y = np.zeros(nrows, dtype=values.dtype)
    for i in range(nrows):
        acc = values.dtype.type(0)
        for k in range(int(offsets[i]), int(offsets[i + 1])):
            acc = acc + values[k] * x[int(cols[k])]
        y[i] = acc
    return y


def load_tiny():
    offsets = np.array([0, 2, 3, 5], dtype=np.int32)
    cols = np.array([0, 2, 1, 0, 2], dtype=np.int32)
    values = np.array([2.0, 1.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    return offsets, cols, values, x


def write_payload(path: Path | None, payload: dict) -> None:
    print(json.dumps(payload, indent=2))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def import_pytaco():
    try:
        import pytaco as pt
        from pytaco import compressed, dense
    except ImportError as exc:
        return None, None, None, exc
    return pt, compressed, dense, None


def run_pytaco(pt, compressed, dense, offsets, cols, values, x):
    nrows = offsets.shape[0] - 1
    ncols = int(x.shape[0])
    csr = pt.format([dense, compressed])
    matrix = pt.tensor([nrows, ncols], csr)
    for i in range(nrows):
        for k in range(int(offsets[i]), int(offsets[i + 1])):
            matrix.insert([i, int(cols[k])], float(values[k]))
    matrix.pack()
    vector = pt.from_array(x)
    result = pt.tensor([nrows], pt.format([dense]))
    i, j = pt.get_index_vars(2)
    result[i] = matrix[i, j] * vector[j]
    result.evaluate()
    return np.array([result[idx] for idx in range(nrows)], dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    offsets, cols, values, x = load_tiny()
    reference = cpu_spmv(3, offsets, cols, values, x)

    pt, compressed, dense, import_error = import_pytaco()
    if pt is None:
        payload = {
            "status": "skipped",
            "reason": f"pytaco is not installed: {import_error}",
            "cli": shutil.which("taco"),
        }
        write_payload(args.json, payload)
        return 77

    try:
        candidate = run_pytaco(pt, compressed, dense, offsets, cols, values, x)
    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "failed",
            "reason": f"TACO compilation or execution failed: {exc}",
        }
        write_payload(args.json, payload)
        return 1

    max_abs = float(np.max(np.abs(candidate - reference)))
    passed = bool(np.allclose(candidate, reference, atol=1e-12, rtol=1e-12))
    payload = {
        "status": "ran",
        "backend": "pytaco",
        "expression": "y[i] = A[i, j] * x[j]",
        "format": "CSR = dense x compressed",
        "reference": reference.tolist(),
        "candidate": candidate.tolist(),
        "max_abs_error": max_abs,
        "correctness_passed": passed,
        "note": "TACO CPU execution is not a CUDA performance baseline.",
    }
    write_payload(args.json, payload)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

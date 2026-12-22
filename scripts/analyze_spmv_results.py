#!/usr/bin/env python3
"""Analyze SpMV benchmark CSVs and write plots from measured data only.

Estimated bandwidth uses an algorithmic byte model. It is not a hardware-counter
measurement of DRAM traffic.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

INDEX_BYTES = 4


def scalar_bytes(precision: str) -> int:
    if precision == "fp32":
        return 4
    if precision == "fp64":
        return 8
    raise ValueError(f"unsupported precision: {precision}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def algorithmic_bytes(row: dict[str, str], include_gathered_x: bool) -> int:
    nrows = int(row["nrows"])
    ncols = int(row["ncols"])
    nnz = int(row["nnz"])
    value_bytes = scalar_bytes(row["precision"])
    csr = (nrows + 1) * INDEX_BYTES + nnz * INDEX_BYTES + nnz * value_bytes
    vectors = ncols * value_bytes + nrows * value_bytes
    if include_gathered_x:
        vectors = nnz * value_bytes + nrows * value_bytes
    return csr + vectors


def gflops(nnz: int, milliseconds: float) -> float | None:
    if milliseconds <= 0.0 or nnz <= 0:
        return None
    return (2.0 * nnz) / (milliseconds * 1.0e6)


def bandwidth_gbs(nbytes: int, milliseconds: float) -> float | None:
    if milliseconds <= 0.0 or nbytes <= 0:
        return None
    return nbytes / (milliseconds * 1.0e6)


def enrich(row: dict[str, str]) -> dict:
    kernel_ms = float(row["kernel_event_median_ms"])
    nnz = int(row["nnz"])
    bytes_cached_x = algorithmic_bytes(row, include_gathered_x=False)
    bytes_gathered_x = algorithmic_bytes(row, include_gathered_x=True)
    flops = 2.0 * nnz
    intensity = (flops / bytes_cached_x) if bytes_cached_x else None
    return {
        "source": row.get("_source", ""),
        "implementation": row["implementation"],
        "precision": row["precision"],
        "matrix": row["matrix"],
        "nrows": int(row["nrows"]),
        "ncols": int(row["ncols"]),
        "nnz": nnz,
        "kernel_event_median_ms": kernel_ms,
        "resident_wall_median_ms": float(row["resident_wall_median_ms"]),
        "per_call_wall_median_ms": float(row["per_call_wall_median_ms"]),
        "oneshot_wall_median_ms": float(row["oneshot_wall_median_ms"]),
        "gflops_kernel": gflops(nnz, kernel_ms),
        "estimated_bytes_x_once": bytes_cached_x,
        "estimated_bytes_x_gathered": bytes_gathered_x,
        "estimated_gbs_x_once": bandwidth_gbs(bytes_cached_x, kernel_ms),
        "estimated_gbs_x_gathered": bandwidth_gbs(bytes_gathered_x, kernel_ms),
        "arithmetic_intensity_flops_per_byte_x_once": intensity,
        "correctness_passed": row["correctness_passed"],
    }


def write_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def maybe_plot(rows: list[dict], output_dir: Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    written: list[str] = []
    colors = {
        "cpu": "#4c4c4c",
        "cpu_reference": "#4c4c4c",
        "cpu_serial_compute": "#7a7a7a",
        "cpu_openmp_compute": "#2b2b2b",
        "cuda_thread_per_row": "#0072b2",
        "cuda_warp_per_row": "#e69f00",
        "cuda_short_rows": "#009e73",
        "cuda_adaptive": "#56b4e9",
        "cuda_generated_lpr8": "#d55e00",
        "cuda_generated_lpr16": "#cc79a7",
        "cusparse": "#000000",
    }

    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["matrix"], row["precision"]), []).append(row)

    for (matrix, precision), items in groups.items():
        labels = [item["implementation"] for item in items]
        kernel = [item["kernel_event_median_ms"] for item in items]
        per_call = [item["per_call_wall_median_ms"] for item in items]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        axes[0].bar(labels, kernel, color=[colors.get(label, "#666666") for label in labels])
        axes[0].set_title(f"{matrix} {precision}: kernel median")
        axes[0].set_ylabel("milliseconds")
        axes[0].tick_params(axis="x", rotation=30)
        axes[1].bar(labels, per_call, color=[colors.get(label, "#666666") for label in labels])
        axes[1].set_title(f"{matrix} {precision}: per-call host latency")
        axes[1].set_ylabel("milliseconds")
        axes[1].tick_params(axis="x", rotation=30)
        fig.tight_layout()
        out = output_dir / f"{matrix}_{precision}_latency.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        written.append(str(out))

        gflops_vals = [item["gflops_kernel"] or 0.0 for item in items]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.bar(labels, gflops_vals, color=[colors.get(label, "#666666") for label in labels])
        ax.set_title(f"{matrix} {precision}: effective GFLOP/s from kernel median")
        ax.set_ylabel("GFLOP/s using 2*nnz / time")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        out = output_dir / f"{matrix}_{precision}_gflops.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        written.append(str(out))
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="append", required=True, help="Measured benchmark CSV")
    parser.add_argument("--sidecar", action="append", default=[], help="Optional metadata sidecar")
    parser.add_argument("--output-dir", required=True, help="Directory for summary CSV and plots")
    args = parser.parse_args()

    measured: list[dict[str, str]] = []
    for csv_path in args.csv:
        path = Path(csv_path)
        if not path.is_file():
            raise SystemExit(f"CSV not found: {path}")
        for row in read_csv(path):
            row["_source"] = str(path)
            measured.append(row)
    if not measured:
        raise SystemExit("no benchmark rows found")

    enriched = [enrich(row) for row in measured]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "spmv_analysis_summary.csv"
    write_summary(summary_path, enriched)

    notes = {
        "byte_model": (
            "estimated_bytes_x_once counts CSR arrays, one read of x, and one write of y. "
            "estimated_bytes_x_gathered counts one x load per nonzero. Neither quantity is "
            "measured DRAM traffic."
        ),
        "gflops": "Effective GFLOP/s uses 2*nnz operations divided by the kernel median time.",
        "plots": maybe_plot(enriched, output_dir),
        "sidecars": args.sidecar,
    }
    (output_dir / "spmv_analysis_notes.json").write_text(
        json.dumps(notes, indent=2), encoding="utf-8"
    )
    print(f"wrote {summary_path}")
    for plot in notes["plots"]:
        print(f"wrote {plot}")
    if not notes["plots"]:
        print("matplotlib is unavailable; summary CSV was written without plots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build architecture-separated SpMV tables and plots from recorded CSVs.

Cross-GPU claims are emitted only when at least two distinct measured GPU
identities are present. Adaptive regret is adaptive time divided by the fastest
measured custom kernel time on the same run, matrix, precision, and timing scope.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

CUSTOM_KERNELS = [
    "cuda_thread_per_row",
    "cuda_warp_per_row",
    "cuda_short_rows",
    "cuda_generated_lpr8",
    "cuda_generated_lpr16",
]


def canonical_implementation(name: str) -> str:
    if name == "cuda_adaptive" or name.startswith("cuda_adaptive:"):
        return "cuda_adaptive"
    return name
SCOPES = [
    "kernel_event_median_ms",
    "resident_wall_median_ms",
    "per_call_wall_median_ms",
    "oneshot_wall_median_ms",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_sidecar(csv_path: Path) -> dict:
    sidecar = Path(str(csv_path) + ".meta.json")
    if not sidecar.is_file():
        return {}
    with sidecar.open(encoding="utf-8") as handle:
        return json.load(handle)


def gpu_identity(row: dict, sidecar: dict) -> str:
    gpu = sidecar.get("gpu") or row.get("device") or "unknown"
    capability = sidecar.get("gpu_compute_capability") or "unknown"
    return f"{gpu}|cc{capability}"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    if len(ordered) == 1:
        return ordered[0]
    idx = p * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "samples": len(values),
        "median": statistics.median(values),
        "p25": percentile(values, 0.25),
        "p75": percentile(values, 0.75),
        "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def collect(csv_paths: list[Path]) -> list[dict]:
    records = []
    for csv_path in csv_paths:
        sidecar = load_sidecar(csv_path)
        for row in read_csv(csv_path):
            item = dict(row)
            item["implementation_raw"] = row["implementation"]
            item["implementation"] = canonical_implementation(row["implementation"])
            item["_csv"] = str(csv_path)
            item["_sidecar"] = sidecar
            item["_gpu_id"] = gpu_identity(row, sidecar)
            item["_run_id"] = sidecar.get("run_id", csv_path.parent.name)
            item["_suite_role"] = sidecar.get("suite_role", "unspecified")
            item["_cuda_architectures"] = sidecar.get("cuda_architectures", "unknown")
            records.append(item)
    return records


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def grouped_tables(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    meta: dict[tuple, dict] = {}
    for row in records:
        for scope in SCOPES:
            key = (
                row["_gpu_id"],
                row["_suite_role"],
                row["matrix"],
                row["precision"],
                row["implementation"],
                scope,
            )
            groups[key].append(float(row[scope]))
            meta[key] = {
                "gpu_id": row["_gpu_id"],
                "suite_role": row["_suite_role"],
                "matrix": row["matrix"],
                "precision": row["precision"],
                "implementation": row["implementation"],
                "timing_scope": scope.replace("_median_ms", ""),
                "cuda_architectures": row["_cuda_architectures"],
            }
    tables = []
    for key, values in sorted(groups.items()):
        stats = summarize(values)
        tables.append({**meta[key], **stats})
    return tables


def per_run_lookup(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    lookup: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in records:
        key = (
            row["_gpu_id"],
            row["_run_id"],
            row["_suite_role"],
            row["matrix"],
            row["precision"],
        )
        lookup[key][row["implementation"]] = row
    return lookup


def adaptive_regret_rows(records: list[dict]) -> list[dict]:
    rows = []
    for key, impls in sorted(per_run_lookup(records).items()):
        if "cuda_adaptive" not in impls:
            continue
        custom_times = []
        fastest_name = ""
        fastest_time = math.inf
        for name in CUSTOM_KERNELS:
            if name not in impls:
                continue
            value = float(impls[name]["kernel_event_median_ms"])
            custom_times.append(value)
            if value < fastest_time:
                fastest_time = value
                fastest_name = name
        if not custom_times or fastest_time <= 0.0:
            continue
        adaptive = float(impls["cuda_adaptive"]["kernel_event_median_ms"])
        gpu_id, run_id, role, matrix, precision = key
        rows.append(
            {
                "gpu_id": gpu_id,
                "run_id": run_id,
                "suite_role": role,
                "matrix": matrix,
                "precision": precision,
                "adaptive_kernel_median_ms": adaptive,
                "fastest_custom_kernel": fastest_name,
                "fastest_custom_kernel_median_ms": fastest_time,
                "adaptive_regret": adaptive / fastest_time,
                "adaptive_matches_fastest": abs(adaptive - fastest_time) <= 1.0e-12,
            }
        )
    return rows


def cusparse_win_rows(records: list[dict]) -> list[dict]:
    rows = []
    competitors = CUSTOM_KERNELS + ["cuda_adaptive"]
    for key, impls in sorted(per_run_lookup(records).items()):
        if "cusparse" not in impls:
            continue
        cusparse = float(impls["cusparse"]["kernel_event_median_ms"])
        others = [
            (name, float(impls[name]["kernel_event_median_ms"]))
            for name in competitors
            if name in impls
        ]
        if not others:
            continue
        best_name, best_time = min(others, key=lambda item: item[1])
        gpu_id, run_id, role, matrix, precision = key
        rows.append(
            {
                "gpu_id": gpu_id,
                "run_id": run_id,
                "suite_role": role,
                "matrix": matrix,
                "precision": precision,
                "cusparse_kernel_median_ms": cusparse,
                "best_custom_or_adaptive": best_name,
                "best_custom_or_adaptive_median_ms": best_time,
                "cusparse_wins": cusparse < best_time,
            }
        )
    return rows


def maybe_plot(tables: list[dict], regret: list[dict], output_dir: Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    written: list[str] = []
    kernel_rows = [row for row in tables if row["timing_scope"] == "kernel_event"]
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in kernel_rows:
        groups[(row["gpu_id"], row["matrix"], row["precision"])].append(row)

    for (gpu_id, matrix, precision), items in groups.items():
        labels = [item["implementation"] for item in items]
        values = [item["median"] for item in items]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ax.bar(labels, values)
        ax.set_title(f"{gpu_id}: {matrix} {precision} kernel median")
        ax.set_ylabel("milliseconds")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        safe = "".join(ch if ch.isalnum() else "_" for ch in f"{gpu_id}_{matrix}_{precision}")
        out = output_dir / f"{safe}_kernel.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        written.append(str(out))

    if regret:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        labels = [
            f"{row['gpu_id']}|{row['matrix']}|{row['precision']}|{row['run_id']}"
            for row in regret
        ]
        ax.bar(range(len(regret)), [row["adaptive_regret"] for row in regret])
        ax.axhline(1.0, color="black", linewidth=1.0)
        ax.set_title("Adaptive regret vs fastest measured custom kernel")
        ax.set_ylabel("adaptive / fastest custom")
        ax.set_xticks(range(len(regret)))
        ax.set_xticklabels(labels, rotation=60, ha="right")
        fig.tight_layout()
        out = output_dir / "adaptive_regret.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        written.append(str(out))
    return written


def discover_csvs(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_file() and path.suffix == ".csv":
            paths.append(path)
        elif path.is_dir():
            paths.extend(sorted(path.rglob("*.csv")))
        else:
            raise SystemExit(f"CSV or directory not found: {path}")
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        if path.name.endswith("_summary.csv") or path.name.startswith("cross_arch_"):
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    csv_paths = discover_csvs(args.input)
    if not csv_paths:
        raise SystemExit("no benchmark CSVs found")
    records = collect(csv_paths)
    if not records:
        raise SystemExit("no benchmark rows found")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = grouped_tables(records)
    regret = adaptive_regret_rows(records)
    cusparse_wins = cusparse_win_rows(records)
    write_csv(output_dir / "cross_arch_timing_summary.csv", tables)
    if regret:
        write_csv(output_dir / "cross_arch_adaptive_regret.csv", regret)
    if cusparse_wins:
        write_csv(output_dir / "cross_arch_cusparse_wins.csv", cusparse_wins)

    gpu_ids = sorted({row["_gpu_id"] for row in records})
    measured_gpus = [
        gpu_id for gpu_id in gpu_ids if not gpu_id.startswith("none|") and "unknown" not in gpu_id
    ]
    notes = {
        "csv_files": [str(path) for path in csv_paths],
        "gpu_identities": gpu_ids,
        "measured_gpu_identities": measured_gpus,
        "cross_gpu_comparison_allowed": len(measured_gpus) >= 2,
        "cross_gpu_note": (
            "Cross-GPU tables are omitted until at least two distinct measured GPU "
            "identities are present."
            if len(measured_gpus) < 2
            else "Multiple measured GPU identities were found. Keep architecture-specific "
            "tables separate and treat any combined comparison as recorded data only."
        ),
        "adaptive_regret_definition": (
            "adaptive kernel median / fastest measured custom kernel median on the same "
            "run, matrix and precision"
        ),
        "cusparse_win_definition": (
            "cuSPARSE kernel median strictly smaller than every measured custom kernel "
            "and adaptive dispatch"
        ),
        "plots": maybe_plot(tables, regret, output_dir),
    }

    if notes["cross_gpu_comparison_allowed"]:
        comparison = []
        by_case: dict[tuple, list[dict]] = defaultdict(list)
        for row in tables:
            if row["timing_scope"] != "kernel_event":
                continue
            by_case[(row["matrix"], row["precision"], row["implementation"], row["suite_role"])].append(
                row
            )
        for key, items in sorted(by_case.items()):
            if len({item["gpu_id"] for item in items}) < 2:
                continue
            matrix, precision, implementation, role = key
            comparison.append(
                {
                    "matrix": matrix,
                    "precision": precision,
                    "implementation": implementation,
                    "suite_role": role,
                    "gpu_medians": {item["gpu_id"]: item["median"] for item in items},
                }
            )
        (output_dir / "cross_arch_gpu_comparison.json").write_text(
            json.dumps(comparison, indent=2), encoding="utf-8"
        )

    (output_dir / "cross_arch_analysis_notes.json").write_text(
        json.dumps(notes, indent=2), encoding="utf-8"
    )
    print(f"wrote analysis under {output_dir}")
    if not notes["cross_gpu_comparison_allowed"]:
        print(notes["cross_gpu_note"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

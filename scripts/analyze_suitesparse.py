#!/usr/bin/env python3
"""Summarize results written by scripts/slurm_suitesparse_eval.sbatch.

Each --input is one GPU directory with spmv/ and spmm/ subdirectories. Values are
medians over the independent runs of each run's median. The SpMM tile size is
chosen per GPU, precision and width from tuning matrices only and is then
reported, unchanged, on the held-out matrices.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

SCOPES = ("cpu_compute", "kernel_event", "resident_wall", "per_call_wall", "oneshot_wall")
SPMV_CUSTOM = (
    "cuda_thread_per_row",
    "cuda_warp_per_row",
    "cuda_short_rows",
    "cuda_generated_lpr8",
    "cuda_generated_lpr16",
)
SPMM_BASELINE = ("cuda_thread", "cuda_warp")
SPMM_TILED = ("cuda_tiled1", "cuda_tiled4", "cuda_tiled8")
Key = tuple  # (operation, gpu, role, matrix, precision, width, implementation, scope)


def geomean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def collect(gpu_dir: Path) -> tuple[dict[Key, list[float]], set[str], int]:
    """Samples per key, the measured commits, and the number of rows that failed checks."""
    samples: dict[Key, list[float]] = defaultdict(list)
    commits: set[str] = set()
    failed = 0
    for operation in ("spmv", "spmm"):
        manifest_path = gpu_dir / operation / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        commits.add(f"{manifest['git_commit']} ({manifest['git_worktree']})")
        gpu = manifest["gpu_label"]
        for case in manifest["cases"]:
            path = gpu_dir / operation / case["run_id"] / f"{case['id']}.csv"
            for row in read_rows(path):
                if row["correctness_passed"] != "1":
                    failed += 1
                    continue
                if operation == "spmm":
                    timings = {row["timing_scope"]: row["median_ms"]}
                    width, name = int(row["width"]), row["implementation"]
                else:
                    name = row["implementation"].split(":")[0]
                    width = 1
                    timings = {
                        scope: row[f"{scope}_median_ms"]
                        for scope in SCOPES
                        if f"{scope}_median_ms" in row
                    }
                    if name.startswith("cpu"):
                        timings = {"cpu_compute": row["resident_wall_median_ms"]}
                for scope, value in timings.items():
                    key = (
                        operation, gpu, case["suite_role"], case["id"], row["precision"],
                        width, name, scope,
                    )
                    samples[key].append(float(value))
    return samples, commits, failed


def select_tiles(medians: dict[Key, float]) -> dict[tuple, str]:
    """(gpu, precision, width) -> tiled implementation with the best tuning geomean."""
    times: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (operation, gpu, role, _matrix, precision, width, name, scope), value in medians.items():
        if (operation, role, scope) == ("spmm", "tuning", "kernel_event") and name in SPMM_TILED:
            times[(gpu, precision, width)][name].append(value)
    return {
        key: min(by_name, key=lambda name: geomean(by_name[name]))
        for key, by_name in times.items()
    }


def lookup(medians: dict[Key, float], case: tuple, names: tuple[str, ...], scope: str):
    found = [(medians[(*case, name, scope)], name) for name in names if (*case, name, scope) in medians]
    return min(found) if found else (math.nan, "")


def comparison_rows(medians: dict[Key, float], tiles: dict[tuple, str]) -> list[dict]:
    rows = []
    for case in sorted({key[:6] for key in medians}):
        operation, gpu, role, matrix, precision, width = case
        kernel = "kernel_event"
        vendor = medians.get((*case, "cusparse", kernel), math.nan)
        if operation == "spmv":
            chosen = "cuda_adaptive"
            custom, custom_name = lookup(medians, case, SPMV_CUSTOM, kernel)
        else:
            chosen = tiles.get((gpu, precision, width), "")
            custom, custom_name = lookup(medians, case, SPMM_BASELINE, kernel)
        chosen_ms = medians.get((*case, chosen, kernel), math.nan)
        cpu, _ = lookup(medians, case, ("cpu_openmp_compute", "cpu_openmp"), "cpu_compute")
        rows.append(
            {
                "operation": operation,
                "gpu": gpu,
                "suite_role": role,
                "matrix": matrix,
                "precision": precision,
                "width": width,
                "chosen": chosen,
                "chosen_kernel_ms": chosen_ms,
                # SpMV: fastest single mapping. SpMM: fastest untiled kernel.
                "other_custom": custom_name,
                "other_custom_kernel_ms": custom,
                "cusparse_kernel_ms": vendor,
                "chosen_over_cusparse": chosen_ms / vendor,
                "cusparse_wins": vendor < chosen_ms,
                "cusparse_beats_all_custom": vendor < min(chosen_ms, custom)
                and vendor < lookup(medians, case, SPMM_TILED + SPMV_CUSTOM, kernel)[0],
                "cpu_openmp_ms": cpu,
                "chosen_resident_ms": medians.get((*case, chosen, "resident_wall"), math.nan),
                "cusparse_resident_ms": medians.get((*case, "cusparse", "resident_wall"), math.nan),
                "chosen_per_call_ms": medians.get((*case, chosen, "per_call_wall"), math.nan),
                "cusparse_per_call_ms": medians.get((*case, "cusparse", "per_call_wall"), math.nan),
                "chosen_oneshot_ms": medians.get((*case, chosen, "oneshot_wall"), math.nan),
                "cusparse_oneshot_ms": medians.get((*case, "cusparse", "oneshot_wall"), math.nan),
            }
        )
    return rows


def summarize_group(key: tuple, rows: list[dict]) -> dict:
    """Geometric means and cuSPARSE wins for one operation, GPU, split, precision and width."""
    result = dict(zip(("operation", "gpu", "suite_role", "precision", "width"), key))
    result["cases"] = len(rows)
    result["geomean_kernel_chosen_over_cusparse"] = round(
        geomean([row["chosen_over_cusparse"] for row in rows]), 4)
    result["geomean_kernel_other_custom_over_chosen"] = round(
        geomean([row["other_custom_kernel_ms"] / row["chosen_kernel_ms"] for row in rows]), 4)
    result["cusparse_wins_kernel"] = [row["matrix"] for row in rows if row["cusparse_wins"]]
    result["cusparse_beats_every_custom_kernel"] = [
        row["matrix"] for row in rows if row["cusparse_beats_all_custom"]]
    for scope in ("resident", "per_call", "oneshot"):
        result[f"cusparse_wins_{scope}"] = [
            row["matrix"] for row in rows if row[f"cusparse_{scope}_ms"] < row[f"chosen_{scope}_ms"]]
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()}
            )


def markdown(rows: list[dict]) -> str:
    lines = []
    for operation in ("spmv", "spmm"):
        for gpu in sorted({row["gpu"] for row in rows}):
            for role in ("heldout", "tuning"):
                part = [
                    row for row in rows
                    if (row["operation"], row["gpu"], row["suite_role"]) == (operation, gpu, role)
                ]
                if not part:
                    continue
                lines += [
                    f"### {operation} {gpu} {role}",
                    "",
                    "| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms "
                    "| cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |",
                    "| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
                ]
                for row in part:
                    lines.append(
                        f"| {row['matrix']} | {row['precision']} | {row['width']} | {row['chosen']} "
                        f"| {row['chosen_kernel_ms']:.4f} | {row['other_custom']} "
                        f"| {row['other_custom_kernel_ms']:.4f} | {row['cusparse_kernel_ms']:.4f} "
                        f"| {row['chosen_over_cusparse']:.2f} | {row['cpu_openmp_ms']:.3f} |"
                    )
                lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    medians: dict[Key, float] = {}
    spread = []
    commits: set[str] = set()
    failed = 0
    for gpu_dir in args.input:
        samples, gpu_commits, gpu_failed = collect(gpu_dir)
        if not samples:
            raise SystemExit(f"no results under {gpu_dir}")
        commits |= gpu_commits
        failed += gpu_failed
        for key, values in samples.items():
            medians[key] = statistics.median(values)
            names = ("operation", "gpu", "suite_role", "matrix", "precision", "width",
                     "implementation", "timing_scope")
            spread.append(
                dict(zip(names, key))
                | {"runs": len(values), "median_ms": medians[key],
                   "min_run_ms": min(values), "max_run_ms": max(values)}
            )
    tiles = select_tiles(medians)
    rows = comparison_rows(medians, tiles)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "timing_summary.csv", sorted(spread, key=lambda r: tuple(map(str, r.values()))))
    write_csv(args.output_dir / "comparison.csv", rows)
    (args.output_dir / "tables.md").write_text(markdown(rows), encoding="utf-8", newline="\n")

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if not math.isnan(row["chosen_over_cusparse"]):
            groups[(row["operation"], row["gpu"], row["suite_role"], row["precision"], row["width"])
                   ].append(row)
    summary = {
        "measured_commits": sorted(commits),
        "rows_failing_correctness": failed,
        "tile_selection": [
            {"gpu": gpu, "precision": precision, "width": width, "implementation": name}
            for (gpu, precision, width), name in sorted(tiles.items())
        ],
        "tile_selection_rule": "lowest geometric mean kernel_event time over tuning matrices",
        "groups": [summarize_group(key, part) for key, part in sorted(groups.items())],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

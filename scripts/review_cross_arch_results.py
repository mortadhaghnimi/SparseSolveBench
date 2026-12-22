#!/usr/bin/env python3
"""Verify archived Clipper cross-architecture results and write review tables.

The script reads raw CSVs and sidecars. It does not invent measurements, does
not rewrite original files, and does not treat a nonzero git_status count as a
clean source tree.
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
GPU_IMPLS = CUSTOM_KERNELS + ["cuda_adaptive", "cusparse"]
CPU_IMPLS = ["cpu_reference", "cpu_serial_compute", "cpu_openmp_compute"]
SCOPES = [
    "kernel_event_median_ms",
    "resident_wall_median_ms",
    "per_call_wall_median_ms",
    "oneshot_wall_median_ms",
]
EXPECTED_JOBS = {
    "rtx8000": {
        "job_id": "864625",
        "gpu_contains": "RTX 8000",
        "compute_capability": "7.5",
        "cuda_architectures": "75",
    },
    "h100": {
        "job_id": "864626",
        "gpu_contains": "H100",
        "compute_capability": "9.0",
        "cuda_architectures": "90",
    },
    "v100s": {
        "job_id": "864627",
        "gpu_contains": "V100S",
        "compute_capability": "7.0",
        "cuda_architectures": "70",
    },
}
EXPECTED_COMMIT = "de7bc6bc031fcb927174c31e6e4f60f4b5a0817c"
MEASURED_CASES = [
    "bcsstk14",
    "poisson256",
    "random_1024_s20261221",
    "poisson512",
    "random_1024_s1",
    "random_1024_s2",
    "random_1024_s3",
    "random_2048_s20261222",
    "skewed_2048_s20261221",
    "longrows_512_s20261221",
]
OPTIONAL_SKIPPED = ["nos5", "west0479", "ash219", "bcsstk13", "gemat11", "bcsstk17"]


def canonical_implementation(name: str) -> str:
    if name == "cuda_adaptive" or name.startswith("cuda_adaptive:"):
        return "cuda_adaptive"
    return name


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def parse_environment(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.startswith("|") and not line.startswith("+"):
            key, value = line.split("=", 1)
            if key.replace("_", "").isalnum():
                values[key] = value
    return values


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "runs": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def find_job_dirs(archive: Path) -> dict[str, Path]:
    found = {}
    for label, expected in EXPECTED_JOBS.items():
        matches = sorted(archive.glob(f"**/cross_arch/{label}/*_{expected['job_id']}"))
        if len(matches) != 1:
            raise SystemExit(f"expected one directory for {label} job {expected['job_id']}, found {matches}")
        found[label] = matches[0]
    return found


def verify_archive(archive: Path) -> tuple[dict, list[dict]]:
    job_dirs = find_job_dirs(archive)
    issues: list[str] = []
    records: list[dict] = []
    jobs = []

    for label, job_dir in job_dirs.items():
        expected = EXPECTED_JOBS[label]
        required = [
            "environment.txt",
            "run_manifest.json",
            "cpu_tests.log",
            "gpu_tests.log",
            "cuda_architectures.txt",
        ]
        missing = [name for name in required if not (job_dir / name).is_file()]
        if missing:
            issues.append(f"{label}: missing {missing}")
            continue

        env = parse_environment(job_dir / "environment.txt")
        manifest = load_json(job_dir / "run_manifest.json")
        cpu_log = (job_dir / "cpu_tests.log").read_text(encoding="utf-8", errors="replace")
        gpu_log = (job_dir / "gpu_tests.log").read_text(encoding="utf-8", errors="replace")
        git_status = env.get("git_status", "")
        porcelain_count = int(git_status) if git_status.isdigit() else None

        if env.get("git_commit") != EXPECTED_COMMIT:
            issues.append(f"{label}: environment commit {env.get('git_commit')}")
        if manifest.get("git_commit") != EXPECTED_COMMIT:
            issues.append(f"{label}: manifest commit {manifest.get('git_commit')}")
        if "CPU tests: 141 checks, 0 failures" not in cpu_log:
            issues.append(f"{label}: CPU tests did not report 141/0")
        if "GPU tests: 198 checks, 0 failures" not in gpu_log:
            issues.append(f"{label}: GPU tests did not report 198/0")
        if "SKIPPED" in gpu_log:
            issues.append(f"{label}: GPU tests reported SKIPPED")
        if manifest.get("warmup") != 10 or manifest.get("repeats") != 50:
            issues.append(f"{label}: unexpected warmup/repeats")
        if manifest.get("precision") != "both" or manifest.get("cpu_threads") != 4:
            issues.append(f"{label}: unexpected precision or thread count")
        if manifest.get("independent_runs") != 3:
            issues.append(f"{label}: expected 3 independent runs")

        csv_paths = sorted(
            path
            for path in job_dir.rglob("*.csv")
            if path.parent.name != "analysis" and not path.name.startswith("cross_arch_")
        )
        if len(csv_paths) != 30:
            issues.append(f"{label}: expected 30 case CSVs, found {len(csv_paths)}")

        fingerprints = defaultdict(set)
        gpu_names = set()
        cpu_names = set()
        worktrees = set()
        for csv_path in csv_paths:
            sidecar_path = Path(str(csv_path) + ".meta.json")
            if not sidecar_path.is_file():
                issues.append(f"missing sidecar for {csv_path}")
                continue
            sidecar = load_json(sidecar_path)
            gpu_names.add(sidecar.get("gpu"))
            cpu_names.add(sidecar.get("cpu"))
            worktrees.add(sidecar.get("git_worktree"))
            if sidecar.get("git_commit") != EXPECTED_COMMIT:
                issues.append(f"{sidecar_path}: commit mismatch")
            if sidecar.get("warmup") != 10 or sidecar.get("repeats") != 50:
                issues.append(f"{sidecar_path}: timing protocol mismatch")
            if sidecar.get("oneshot_warmup") != 1:
                issues.append(f"{sidecar_path}: oneshot warmup is not 1")
            if sidecar.get("precision_request") != "both":
                issues.append(f"{sidecar_path}: precision is not both")
            if sidecar.get("cuda_architectures") != expected["cuda_architectures"]:
                issues.append(f"{sidecar_path}: CUDA architectures mismatch")
            if sidecar.get("gpu_compute_capability") != expected["compute_capability"]:
                issues.append(f"{sidecar_path}: compute capability mismatch")
            if expected["gpu_contains"] not in str(sidecar.get("gpu", "")):
                issues.append(f"{sidecar_path}: GPU name mismatch")
            case_id = csv_path.stem
            fingerprints[case_id].add(
                (
                    sidecar.get("matrix_checksum"),
                    sidecar.get("csr_fingerprint_fp32"),
                    sidecar.get("csr_fingerprint_fp64"),
                    sidecar.get("suite_role"),
                )
            )
            rows = read_csv(csv_path)
            if len(rows) != 20:
                issues.append(f"{csv_path}: expected 20 rows, found {len(rows)}")
            for row in rows:
                if row.get("correctness_passed") not in {"1", "true", "True"}:
                    issues.append(f"{csv_path}: correctness failed for {row.get('implementation')}")
                if int(row["warmup"]) != 10 or int(row["repeats"]) != 50:
                    issues.append(f"{csv_path}: CSV warmup/repeats mismatch")
                item = dict(row)
                item["gpu_label"] = label
                item["job_id"] = expected["job_id"]
                item["run_id"] = sidecar.get("run_id", csv_path.parent.name)
                item["suite_role"] = sidecar.get("suite_role", "unspecified")
                item["case_id"] = case_id
                item["implementation_raw"] = row["implementation"]
                item["implementation"] = canonical_implementation(row["implementation"])
                item["gpu"] = sidecar.get("gpu")
                item["cpu"] = sidecar.get("cpu")
                item["host"] = env.get("host")
                records.append(item)

        skipped_ids = sorted({item["id"] for item in manifest.get("skipped", [])})
        jobs.append(
            {
                "gpu_label": label,
                "job_id": expected["job_id"],
                "job_dir": str(job_dir),
                "host": env.get("host"),
                "gpu_from_nvidia_smi": next(
                    (
                        line
                        for line in (job_dir / "environment.txt").read_text(encoding="utf-8").splitlines()
                        if expected["gpu_contains"] in line
                    ),
                    "",
                ).strip(),
                "git_commit": env.get("git_commit"),
                "git_status_porcelain_lines": porcelain_count,
                "git_worktree": manifest.get("git_worktree"),
                "sidecar_worktrees": sorted(worktrees),
                "cpu_models": sorted(cpu_names),
                "gpu_models": sorted(gpu_names),
                "csv_files": len(csv_paths),
                "cpu_tests": "141 checks, 0 failures",
                "gpu_tests": "198 checks, 0 failures",
                "skipped_optional_matrices": skipped_ids,
                "fingerprints_unique_per_case": all(len(values) == 1 for values in fingerprints.values()),
            }
        )

    sidecar_fps: dict[str, set] = defaultdict(set)
    for label, job_dir in job_dirs.items():
        for csv_path in job_dir.rglob("*.csv"):
            if csv_path.parent.name == "analysis":
                continue
            sidecar_path = Path(str(csv_path) + ".meta.json")
            if not sidecar_path.is_file():
                continue
            sidecar = load_json(sidecar_path)
            sidecar_fps[csv_path.stem].add(
                (
                    sidecar.get("matrix_checksum"),
                    sidecar.get("csr_fingerprint_fp32"),
                    sidecar.get("csr_fingerprint_fp64"),
                )
            )
    fingerprint_mismatches = {
        case_id: [list(item) for item in values]
        for case_id, values in sidecar_fps.items()
        if len(values) != 1
    }
    if fingerprint_mismatches:
        issues.append(f"matrix fingerprints differ across jobs: {sorted(fingerprint_mismatches)}")

    porcelain_listing_present = any(archive.rglob("*git_status*porcelain*")) or any(
        path.name == "git_status.txt" for path in archive.rglob("*")
    )
    report = {
        "archive": str(archive),
        "expected_commit": EXPECTED_COMMIT,
        "clean_source_revision_claimed": False,
        "git_status_meaning": (
            "scripts/slurm_cross_arch_spmv.sbatch records git_status as the line count of "
            "`git status --porcelain`. A nonzero value means the worktree was not clean. "
            "The archive does not include the porcelain listing, so the dirty paths are unknown."
        ),
        "porcelain_listing_present": bool(porcelain_listing_present),
        "jobs": jobs,
        "issues": issues,
        "ok": not issues,
        "record_count": len(records),
        "fingerprint_mismatches": fingerprint_mismatches,
    }
    return report, records


def aggregate(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    meta: dict[tuple, dict] = {}
    for row in records:
        for scope in SCOPES:
            key = (
                row["gpu_label"],
                row["gpu"],
                row["suite_role"],
                row["case_id"],
                row["matrix"],
                row["precision"],
                row["implementation"],
                scope,
            )
            groups[key].append(float(row[scope]))
            meta[key] = {
                "gpu_label": row["gpu_label"],
                "gpu": row["gpu"],
                "cpu": row["cpu"],
                "host": row["host"],
                "suite_role": row["suite_role"],
                "case_id": row["case_id"],
                "matrix": row["matrix"],
                "precision": row["precision"],
                "implementation": row["implementation"],
                "timing_scope": scope.replace("_median_ms", ""),
            }
    tables = []
    for key, values in sorted(groups.items()):
        tables.append({**meta[key], **summarize(values)})
    return tables


def per_run_lookup(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    lookup: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in records:
        key = (
            row["gpu_label"],
            row["run_id"],
            row["suite_role"],
            row["case_id"],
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
        fastest_name = ""
        fastest_time = math.inf
        for name in CUSTOM_KERNELS:
            if name not in impls:
                continue
            value = float(impls[name]["kernel_event_median_ms"])
            if value < fastest_time:
                fastest_time = value
                fastest_name = name
        if fastest_time <= 0.0:
            continue
        adaptive = float(impls["cuda_adaptive"]["kernel_event_median_ms"])
        gpu_label, run_id, role, case_id, matrix, precision = key
        rows.append(
            {
                "gpu_label": gpu_label,
                "run_id": run_id,
                "suite_role": role,
                "case_id": case_id,
                "matrix": matrix,
                "precision": precision,
                "adaptive_raw": impls["cuda_adaptive"]["implementation_raw"],
                "adaptive_kernel_median_ms": adaptive,
                "fastest_custom_kernel": fastest_name,
                "fastest_custom_kernel_median_ms": fastest_time,
                "adaptive_regret": adaptive / fastest_time,
            }
        )
    return rows


def comparison_rows(records: list[dict]) -> list[dict]:
    rows = []
    for key, impls in sorted(per_run_lookup(records).items()):
        gpu_label, run_id, role, case_id, matrix, precision = key
        custom = {
            name: float(impls[name]["kernel_event_median_ms"])
            for name in CUSTOM_KERNELS
            if name in impls
        }
        if not custom or "cusparse" not in impls or "cuda_adaptive" not in impls:
            continue
        best_custom_name, best_custom_time = min(custom.items(), key=lambda item: item[1])
        adaptive_time = float(impls["cuda_adaptive"]["kernel_event_median_ms"])
        cusparse_time = float(impls["cusparse"]["kernel_event_median_ms"])
        serial = float(impls["cpu_serial_compute"]["kernel_event_median_ms"])
        openmp = float(impls["cpu_openmp_compute"]["kernel_event_median_ms"])
        reference = float(impls["cpu_reference"]["kernel_event_median_ms"])
        best_gpu_name, best_gpu_time = min(
            [(name, custom[name]) for name in custom]
            + [("cuda_adaptive", adaptive_time), ("cusparse", cusparse_time)],
            key=lambda item: item[1],
        )
        kernel = best_gpu_time
        oneshot = float(impls[best_gpu_name]["oneshot_wall_median_ms"])
        per_call = float(impls[best_gpu_name]["per_call_wall_median_ms"])
        rows.append(
            {
                "gpu_label": gpu_label,
                "run_id": run_id,
                "suite_role": role,
                "case_id": case_id,
                "matrix": matrix,
                "precision": precision,
                "best_custom_kernel": best_custom_name,
                "best_custom_kernel_ms": best_custom_time,
                "adaptive_kernel_ms": adaptive_time,
                "cusparse_kernel_ms": cusparse_time,
                "best_gpu_kernel": best_gpu_name,
                "best_gpu_kernel_ms": best_gpu_time,
                "cusparse_beats_best_custom": cusparse_time < best_custom_time,
                "cusparse_beats_adaptive": cusparse_time < adaptive_time,
                "cpu_serial_compute_ms": serial,
                "cpu_openmp_compute_ms": openmp,
                "cpu_reference_ms": reference,
                "best_gpu_kernel_vs_serial": serial / best_gpu_time,
                "best_gpu_kernel_vs_openmp": openmp / best_gpu_time,
                "best_gpu_oneshot_ms": oneshot,
                "best_gpu_per_call_ms": per_call,
                "oneshot_over_kernel": oneshot / kernel,
                "oneshot_slower_than_serial": oneshot > serial,
                "per_call_slower_than_serial": per_call > serial,
            }
        )
    return rows


def maybe_plot(tables: list[dict], regret: list[dict], comparisons: list[dict], output_dir: Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    written: list[str] = []
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    heldout = [
        row
        for row in tables
        if row["suite_role"] == "heldout"
        and row["timing_scope"] == "kernel_event"
        and row["precision"] == "fp64"
        and row["implementation"] in GPU_IMPLS
    ]
    cases = sorted({row["case_id"] for row in heldout})
    gpus = ["v100s", "rtx8000", "h100"]
    impl_order = GPU_IMPLS
    colors = {
        "cuda_thread_per_row": "#4C78A8",
        "cuda_warp_per_row": "#F58518",
        "cuda_short_rows": "#54A24B",
        "cuda_generated_lpr8": "#B279A2",
        "cuda_generated_lpr16": "#9D755D",
        "cuda_adaptive": "#E45756",
        "cusparse": "#72B7B2",
    }

    fig, axes = plt.subplots(len(gpus), 1, figsize=(11.5, 10.5), sharex=True)
    for ax, gpu in zip(axes, gpus):
        subset = [row for row in heldout if row["gpu_label"] == gpu]
        x = list(range(len(cases)))
        width = 0.11
        for index, impl in enumerate(impl_order):
            values = []
            for case in cases:
                match = next(
                    (
                        row["median"]
                        for row in subset
                        if row["case_id"] == case and row["implementation"] == impl
                    ),
                    math.nan,
                )
                values.append(match)
            offset = (index - (len(impl_order) - 1) / 2.0) * width
            ax.bar(
                [pos + offset for pos in x],
                values,
                width=width,
                label=impl,
                color=colors[impl],
            )
        ax.set_ylabel("kernel median (ms)")
        ax.set_yscale("log")
        ax.set_title(f"{gpu}: held-out FP64 kernel medians, median of 3 runs")
        ax.set_xticks(x)
        ax.set_xticklabels(cases, rotation=25, ha="right")
    axes[0].legend(ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    path = output_dir / "heldout_fp64_kernel_medians.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharey=True)
    scopes = ["kernel_event", "resident_wall", "per_call_wall", "oneshot_wall"]
    focus_cases = ["poisson512", "skewed_2048_s20261221", "longrows_512_s20261221"]
    for ax, case in zip(axes, focus_cases):
        for gpu, marker in zip(gpus, ["o", "s", "D"]):
            values = []
            for scope in scopes:
                match = next(
                    (
                        row["median"]
                        for row in tables
                        if row["gpu_label"] == gpu
                        and row["case_id"] == case
                        and row["precision"] == "fp64"
                        and row["implementation"] == "cuda_adaptive"
                        and row["timing_scope"] == scope
                    ),
                    math.nan,
                )
                values.append(match)
            ax.plot(scopes, values, marker=marker, label=gpu)
        ax.set_title(f"{case} FP64 adaptive")
        ax.set_ylabel("median time (ms)")
        ax.tick_params(axis="x", rotation=25)
        ax.set_yscale("log")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    path = output_dir / "heldout_fp64_timing_scopes.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))

    fig, axes = plt.subplots(len(gpus), 1, figsize=(10.5, 8.4), sharex=True)
    for ax, gpu in zip(axes, gpus):
        values = []
        for case in cases:
            regrets = [
                row["adaptive_regret"]
                for row in regret
                if row["gpu_label"] == gpu
                and row["case_id"] == case
                and row["precision"] == "fp64"
                and row["suite_role"] == "heldout"
            ]
            values.append(statistics.median(regrets) if regrets else math.nan)
        ax.bar(range(len(cases)), values, color="#E45756")
        ax.axhline(1.0, color="black", linewidth=1.0)
        ax.set_ylabel("adaptive / fastest custom")
        ax.set_title(f"{gpu}: held-out FP64 adaptive regret, median of 3 runs")
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(cases, rotation=25, ha="right")
    fig.tight_layout()
    path = output_dir / "heldout_fp64_adaptive_regret.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))

    fig, axes = plt.subplots(len(gpus), 1, figsize=(10.5, 8.4), sharex=True)
    for ax, gpu in zip(axes, gpus):
        values = []
        for case in cases:
            ratios = [
                row["cusparse_kernel_ms"] / row["best_custom_kernel_ms"]
                for row in comparisons
                if row["gpu_label"] == gpu
                and row["case_id"] == case
                and row["precision"] == "fp64"
                and row["suite_role"] == "heldout"
            ]
            values.append(statistics.median(ratios) if ratios else math.nan)
        ax.bar(range(len(cases)), values, color="#72B7B2")
        ax.axhline(1.0, color="black", linewidth=1.0)
        ax.set_ylabel("cuSPARSE / fastest custom")
        ax.set_title(f"{gpu}: held-out FP64 cuSPARSE kernel ratio, median of 3 runs")
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(cases, rotation=25, ha="right")
    fig.tight_layout()
    path = output_dir / "heldout_fp64_cusparse_ratio.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))
    return written


def headline_notes(tables: list[dict], regret: list[dict], comparisons: list[dict]) -> dict:
    heldout_fp64 = [
        row
        for row in comparisons
        if row["suite_role"] == "heldout" and row["precision"] == "fp64"
    ]
    return {
        "heldout_fp64_run_cases": len(heldout_fp64),
        "cusparse_beats_best_custom": sum(1 for row in heldout_fp64 if row["cusparse_beats_best_custom"]),
        "cusparse_beats_adaptive": sum(1 for row in heldout_fp64 if row["cusparse_beats_adaptive"]),
        "oneshot_slower_than_serial": sum(1 for row in heldout_fp64 if row["oneshot_slower_than_serial"]),
        "per_call_slower_than_serial": sum(1 for row in heldout_fp64 if row["per_call_slower_than_serial"]),
        "adaptive_regret_max": max((row["adaptive_regret"] for row in regret), default=None),
        "adaptive_regret_median": statistics.median([row["adaptive_regret"] for row in regret]) if regret else None,
        "heldout_fp64_kernel_table": [
            row
            for row in tables
            if row["suite_role"] == "heldout"
            and row["precision"] == "fp64"
            and row["timing_scope"] == "kernel_event"
            and row["implementation"] in GPU_IMPLS + ["cpu_serial_compute", "cpu_openmp_compute"]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    archive = Path(args.archive)
    if not archive.is_dir():
        raise SystemExit(f"archive not found: {archive}")

    report, records = verify_archive(archive)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["ok"]:
        print(json.dumps(report["issues"], indent=2))
        raise SystemExit("archive verification failed")

    tables = aggregate(records)
    regret = adaptive_regret_rows(records)
    comparisons = comparison_rows(records)
    write_csv(output_dir / "timing_summary.csv", tables)
    write_csv(output_dir / "adaptive_regret.csv", regret)
    write_csv(output_dir / "backend_comparison.csv", comparisons)
    plots = maybe_plot(tables, regret, comparisons, output_dir)
    notes = headline_notes(tables, regret, comparisons)
    notes["plots"] = plots
    notes["verification_ok"] = True
    (output_dir / "review_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"verified {report['record_count']} rows")
    print(f"wrote review artifacts under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
GPU_SPECS = {
    "rtx8000": {
        "gpu_contains": "RTX 8000",
        "compute_capability": "7.5",
        "cuda_architectures": "75",
    },
    "h100": {
        "gpu_contains": "H100",
        "compute_capability": "9.0",
        "cuda_architectures": "90",
    },
    "v100s": {
        "gpu_contains": "V100S",
        "compute_capability": "7.0",
        "cuda_architectures": "70",
    },
}
CAMPAIGNS = {
    "dirty": {
        "commit": "de7bc6bc031fcb927174c31e6e4f60f4b5a0817c",
        "worktree": "dirty",
        "git_status": {"rtx8000": 6, "h100": 4, "v100s": 6},
        "jobs": {"rtx8000": "864625", "h100": "864626", "v100s": "864627"},
        "layout": "stamp_job",
        "clean_source_revision_claimed": False,
    },
    "clean": {
        "commit": "e2d99332b820333ff0d6cb177d65cd0c2eef1dd5",
        "worktree": "clean",
        "git_status": {"rtx8000": 0, "h100": 0, "v100s": 0},
        "jobs": {"rtx8000": "864716", "h100": "864717", "v100s": "864718"},
        "layout": "gpu_dir",
        "clean_source_revision_claimed": True,
    },
}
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


def campaign_jobs(campaign: str) -> dict[str, dict]:
    spec = CAMPAIGNS[campaign]
    jobs = {}
    for label, gpu in GPU_SPECS.items():
        jobs[label] = {**gpu, "job_id": spec["jobs"][label]}
    return jobs


def find_job_dirs(archive: Path, campaign: str) -> dict[str, Path]:
    found = {}
    expected_jobs = campaign_jobs(campaign)
    layout = CAMPAIGNS[campaign]["layout"]
    for label, expected in expected_jobs.items():
        if layout == "stamp_job":
            matches = sorted(archive.glob(f"**/{label}/*_{expected['job_id']}"))
            matches = [path for path in matches if (path / "environment.txt").is_file()]
        else:
            matches = []
            for candidate in [archive / label, *archive.glob(f"**/{label}")]:
                env_path = candidate / "environment.txt"
                if not env_path.is_file():
                    continue
                env = parse_environment(env_path)
                if env.get("SLURM_JOB_ID") == expected["job_id"] and env.get("gpu_label") == label:
                    matches.append(candidate)
            matches = sorted(set(matches))
        if len(matches) != 1:
            raise SystemExit(
                f"expected one directory for {campaign} {label} job {expected['job_id']}, found {matches}"
            )
        found[label] = matches[0]
    return found


def verify_archive(archive: Path, campaign: str = "dirty") -> tuple[dict, list[dict]]:
    spec = CAMPAIGNS[campaign]
    expected_jobs = campaign_jobs(campaign)
    job_dirs = find_job_dirs(archive, campaign)
    issues: list[str] = []
    records: list[dict] = []
    jobs = []

    for label, job_dir in job_dirs.items():
        expected = expected_jobs[label]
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

        if env.get("git_commit") != spec["commit"]:
            issues.append(f"{label}: environment commit {env.get('git_commit')}")
        if manifest.get("git_commit") != spec["commit"]:
            issues.append(f"{label}: manifest commit {manifest.get('git_commit')}")
        if env.get("SLURM_JOB_ID") != expected["job_id"]:
            issues.append(f"{label}: environment job {env.get('SLURM_JOB_ID')}")
        expected_status = spec["git_status"][label]
        if porcelain_count != expected_status:
            issues.append(f"{label}: git_status {git_status}, expected {expected_status}")
        if manifest.get("git_worktree") != spec["worktree"]:
            issues.append(f"{label}: manifest worktree {manifest.get('git_worktree')}")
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
            if sidecar.get("git_commit") != spec["commit"]:
                issues.append(f"{sidecar_path}: commit mismatch")
            if sidecar.get("git_worktree") != spec["worktree"]:
                issues.append(f"{sidecar_path}: worktree {sidecar.get('git_worktree')}")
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

    porcelain_listing_present = any(
        "git_porcelain=" in path.read_text(encoding="utf-8", errors="replace")
        for path in archive.rglob("environment.txt")
    )
    if spec["clean_source_revision_claimed"]:
        git_status_meaning = (
            "scripts/slurm_cross_arch_spmv.sbatch records git_status as the line count of "
            "`git status --porcelain`. These clean-source jobs recorded git_status=0 and "
            "sidecar git_worktree=clean for commit "
            f"{spec['commit']}."
        )
    else:
        git_status_meaning = (
            "scripts/slurm_cross_arch_spmv.sbatch records git_status as the line count of "
            "`git status --porcelain`. A nonzero value means the worktree was not clean. "
            "The archive does not include the porcelain listing, so the dirty paths are unknown."
        )
    report = {
        "archive": str(archive),
        "campaign": campaign,
        "expected_commit": spec["commit"],
        "clean_source_revision_claimed": spec["clean_source_revision_claimed"],
        "git_status_meaning": git_status_meaning,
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


def compare_campaigns(clean_tables: list[dict], dirty_tables: list[dict]) -> list[dict]:
    dirty_index = {
        (
            row["gpu_label"],
            row["suite_role"],
            row["case_id"],
            row["precision"],
            row["implementation"],
            row["timing_scope"],
        ): row
        for row in dirty_tables
    }
    rows = []
    for clean in clean_tables:
        key = (
            clean["gpu_label"],
            clean["suite_role"],
            clean["case_id"],
            clean["precision"],
            clean["implementation"],
            clean["timing_scope"],
        )
        dirty = dirty_index.get(key)
        if dirty is None:
            continue
        clean_median = float(clean["median"])
        dirty_median = float(dirty["median"])
        delta = clean_median - dirty_median
        rel = delta / dirty_median if dirty_median else math.nan
        rows.append(
            {
                "gpu_label": clean["gpu_label"],
                "suite_role": clean["suite_role"],
                "case_id": clean["case_id"],
                "precision": clean["precision"],
                "implementation": clean["implementation"],
                "timing_scope": clean["timing_scope"],
                "clean_median_ms": clean_median,
                "dirty_median_ms": dirty_median,
                "clean_minus_dirty_ms": delta,
                "relative_change": rel,
                "clean_min_ms": clean["min"],
                "clean_max_ms": clean["max"],
                "dirty_min_ms": dirty["min"],
                "dirty_max_ms": dirty["max"],
                "clean_run_range_ms": float(clean["max"]) - float(clean["min"]),
                "dirty_run_range_ms": float(dirty["max"]) - float(dirty["min"]),
            }
        )
    return rows


def comparison_notes(rows: list[dict]) -> dict:
    heldout_fp64_kernel = [
        row
        for row in rows
        if row["suite_role"] == "heldout"
        and row["precision"] == "fp64"
        and row["timing_scope"] == "kernel_event"
    ]
    abs_rel = [abs(float(row["relative_change"])) for row in heldout_fp64_kernel]
    return {
        "heldout_fp64_kernel_pairs": len(heldout_fp64_kernel),
        "heldout_fp64_kernel_median_abs_relative_change": statistics.median(abs_rel) if abs_rel else None,
        "heldout_fp64_kernel_max_abs_relative_change": max(abs_rel) if abs_rel else None,
        "heldout_fp64_kernel_within_5_percent": sum(1 for value in abs_rel if value <= 0.05),
        "heldout_fp64_kernel_within_10_percent": sum(1 for value in abs_rel if value <= 0.10),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--campaign", choices=sorted(CAMPAIGNS), default="dirty")
    parser.add_argument("--compare-with", default="")
    parser.add_argument("--compare-campaign", choices=sorted(CAMPAIGNS), default="dirty")
    args = parser.parse_args()

    archive = Path(args.archive)
    if not archive.is_dir():
        raise SystemExit(f"archive not found: {archive}")

    report, records = verify_archive(archive, args.campaign)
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
    notes["campaign"] = args.campaign

    if args.compare_with:
        compare_archive = Path(args.compare_with)
        compare_report, compare_records = verify_archive(compare_archive, args.compare_campaign)
        if not compare_report["ok"]:
            print(json.dumps(compare_report["issues"], indent=2))
            raise SystemExit("comparison archive verification failed")
        compare_tables = aggregate(compare_records)
        clean_tables = tables if args.campaign == "clean" else compare_tables
        dirty_tables = compare_tables if args.campaign == "clean" else tables
        delta_rows = compare_campaigns(clean_tables, dirty_tables)
        write_csv(output_dir / "clean_vs_dirty.csv", delta_rows)
        notes["clean_vs_dirty"] = comparison_notes(delta_rows)

    (output_dir / "review_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"verified {report['record_count']} rows")
    print(f"wrote review artifacts under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

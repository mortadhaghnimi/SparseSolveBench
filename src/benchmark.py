"""Main entry point to run SparseSolveBench and generate all outputs.

Usage:
    python -m src.benchmark
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import json
import os
import platform
import sys
from pathlib import Path

import importlib.metadata
import matplotlib
import numpy as np
import scipy

from .plotting import generate_all_plots
from .preconditioners import PreconditionerSpec
from .problems import build_convection_diffusion_2d, build_poisson_2d
from .solvers import BenchmarkRecord, benchmark_configuration


RTOL = 1e-8
ATOL = 0.0
CG_MAXITER = 5000
GMRES_RESTART = 50
GMRES_MAXITER = 100  # outer restart cycles (up to 5,000 inner Arnoldi iterations)

POISSON_GRIDS = [16, 32, 64, 96, 128, 192]
CONVDIFF_GRIDS = [16, 32, 64, 96, 128]
CONVDIFF_CENTERED_GRIDS = [32, 64, 96]

POISSON_TRACE_N = 128
CONVDIFF_TRACE_N = 128


def collect_environment() -> dict:
    """Capture machine, OS, Python, and package metadata for reproducibility."""
    env_vars = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        if k in os.environ
    }
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "pytest": importlib.metadata.version("pytest"),
        },
        "thread_env_vars": env_vars,
        "benchmark_config": {
            "rtol": RTOL,
            "atol": ATOL,
            "cg_maxiter": CG_MAXITER,
            "gmres_restart": GMRES_RESTART,
            "gmres_maxiter_outer": GMRES_MAXITER,
            "poisson_grids": POISSON_GRIDS,
            "convdiff_grids": CONVDIFF_GRIDS,
            "convdiff_centered_grids": CONVDIFF_CENTERED_GRIDS,
        },
    }


def run_benchmark(
    out_root: Path,
    n_warmup: int = 1,
    n_repeats: int = 5,
    skip_plots: bool = False,
) -> list[BenchmarkRecord]:
    """Execute the full benchmark suite and write CSV, JSON, and figure artifacts."""
    results_dir = out_root / "results"
    figures_dir = out_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    env_info = collect_environment()
    env_info["benchmark_config"]["n_warmup"] = n_warmup
    env_info["benchmark_config"]["n_repeats"] = n_repeats
    (results_dir / "environment.json").write_text(
        json.dumps(env_info, indent=2), encoding="utf-8"
    )

    records: list[BenchmarkRecord] = []
    traces: list[dict] = []

    pc_none = PreconditionerSpec(name="none", kind="none")
    pc_jacobi = PreconditionerSpec(name="jacobi", kind="jacobi")
    pc_ilu_loose = PreconditionerSpec(name="ilu_loose", kind="ilu", drop_tol=1e-2, fill_factor=10.0)
    pc_ilu_tight = PreconditionerSpec(name="ilu_tight", kind="ilu", drop_tol=1e-4, fill_factor=20.0)

    def _log(rec: BenchmarkRecord) -> None:
        t_tot = f"{rec.total_time_median_s * 1e3:8.2f} ms" if rec.total_time_median_s is not None else "       N/A"
        it_str = f"{rec.iterations:5d}" if rec.iterations is not None else "  N/A"
        res_str = f"{rec.rel_true_residual:.2e}" if rec.rel_true_residual is not None else "     N/A"
        print(
            f"{rec.problem:28s} | {rec.solver:5s} | {rec.preconditioner:10s} | "
            f"{rec.status:14s} | it={it_str} | res={res_str} | total={t_tot}",
            flush=True,
        )

    print("Running Problem Family A: 2D Poisson (SPD, CG)", flush=True)
    for n in POISSON_GRIDS:
        system = build_poisson_2d(n)
        for spec in (pc_none, pc_jacobi):
            rec, trace = benchmark_configuration(
                system=system,
                solver="cg",
                precond_spec=spec,
                rtol=RTOL,
                atol=ATOL,
                maxiter=CG_MAXITER,
                n_warmup=n_warmup,
                n_repeats=n_repeats,
                record_history=(n == POISSON_TRACE_N),
            )
            records.append(rec)
            if trace is not None:
                traces.append(trace)
            _log(rec)

    cd_specs = (pc_none, pc_jacobi, pc_ilu_loose, pc_ilu_tight)
    cd_regimes = [
        ("convdiff_upwind_mod", 0.05, 1.0, 0.5, "upwind", CONVDIFF_GRIDS, CONVDIFF_TRACE_N),
        ("convdiff_upwind_strong", 0.005, 1.0, 0.5, "upwind", CONVDIFF_GRIDS, CONVDIFF_TRACE_N),
        ("convdiff_centered_hard", 0.002, 1.0, 0.5, "centered", CONVDIFF_CENTERED_GRIDS, None),
    ]

    for fam_name, eps, vx, vy, scheme, grids, trace_n in cd_regimes:
        print(f"\nRunning Problem Family B: {fam_name} (eps={eps}, v=({vx},{vy}), scheme={scheme}, GMRES({GMRES_RESTART}))")
        for n in grids:
            system = build_convection_diffusion_2d(
                n=n, epsilon=eps, vx=vx, vy=vy, scheme=scheme, family_name=fam_name
            )
            for spec in cd_specs:
                rec, trace = benchmark_configuration(
                    system=system,
                    solver="gmres",
                    precond_spec=spec,
                    rtol=RTOL,
                    atol=ATOL,
                    maxiter=GMRES_MAXITER,
                    restart=GMRES_RESTART,
                    n_warmup=n_warmup,
                    n_repeats=n_repeats,
                    record_history=(trace_n is not None and n == trace_n),
                )
                records.append(rec)
                if trace is not None:
                    traces.append(trace)
                _log(rec)

    csv_path = results_dir / "benchmark_results.csv"
    fieldnames = [f.name for f in dataclasses.fields(BenchmarkRecord)]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(dataclasses.asdict(rec))

    traces_path = results_dir / "convergence_traces.json"
    traces_path.write_text(json.dumps(traces, indent=2), encoding="utf-8")

    if not skip_plots:
        print("\nGenerating figures...")
        generate_all_plots(csv_path=csv_path, traces_path=traces_path, out_dir=figures_dir)

    print(f"\nDone. Wrote {len(records)} rows to {csv_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SparseSolveBench.")
    parser.add_argument("--warmup", type=int, default=1, help="Number of untimed warm-up runs.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed repetitions.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating matplotlib figures.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    run_benchmark(out_root=root, n_warmup=args.warmup, n_repeats=args.repeats, skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()

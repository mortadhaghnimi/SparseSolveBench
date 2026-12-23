"""Benchmark multigrid on linear problems and on the nonlinear Bratu problem.

Run from the repository root: python -m src.nonlinear_benchmark
"""

from __future__ import annotations

import csv
import json
import platform
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.sparse.linalg import LinearOperator, cg

from .multigrid import Multigrid
from .nonlinear import PRECONDITIONERS, solve_bratu
from .problems import build_poisson_2d
from .variable_diffusion import build_variable_diffusion

GRIDS = (31, 63, 127, 255)
LAMBDAS = (1.0, 6.0, 6.8)
REPEATS = 5
LINEAR_RTOL = 1e-8


def solve_linear(system, method: str) -> tuple[np.ndarray, int, float, float]:
    """Return solution, CG iterations, setup seconds and solve seconds."""
    A, b = system.matrix, system.rhs
    start = time.perf_counter()
    if method == "none":
        M = None
    elif method == "jacobi":
        diagonal = A.diagonal()
        M = LinearOperator(A.shape, matvec=lambda x: x / diagonal, dtype=np.float64)
    else:
        M = Multigrid(A, system.grid_n).as_operator()
    setup = time.perf_counter() - start

    count = 0

    def callback(_):
        nonlocal count
        count += 1

    start = time.perf_counter()
    x, info = cg(A, b, M=M, rtol=LINEAR_RTOL, atol=0.0, callback=callback)
    solve = time.perf_counter() - start
    if info != 0:
        raise RuntimeError(f"CG did not converge: {system.name}, {method}")
    return x, count, setup, solve


def run_linear() -> list[dict]:
    rows = []
    for n in GRIDS:
        for name, system in (
            ("poisson", build_poisson_2d(n)),
            ("variable_diffusion_c99", build_variable_diffusion(n, 99.0)),
        ):
            for method in ("none", "jacobi", "mg"):
                solve_linear(system, method)  # warm-up
                runs = [solve_linear(system, method) for _ in range(REPEATS)]
                x, count, _, _ = runs[0]
                residual = np.linalg.norm(system.rhs - system.matrix @ x)
                rows.append(
                    {
                        "problem": name,
                        "n": n,
                        "unknowns": n * n,
                        "method": method,
                        "cg_iterations": count,
                        "true_relative_residual": residual / np.linalg.norm(system.rhs),
                        "setup_median_s": statistics.median(r[2] for r in runs),
                        "solve_median_s": statistics.median(r[3] for r in runs),
                        "total_median_s": statistics.median(r[2] + r[3] for r in runs),
                    }
                )
    return rows


def run_bratu() -> list[dict]:
    rows = []
    for lam in LAMBDAS:
        for n in GRIDS:
            for method in PRECONDITIONERS:
                solve_bratu(n, lam, method)  # warm-up
                times = []
                for _ in range(REPEATS):
                    start = time.perf_counter()
                    result = solve_bratu(n, lam, method)
                    times.append(time.perf_counter() - start)
                rows.append(
                    {
                        "lambda": lam,
                        "n": n,
                        "unknowns": n * n,
                        "method": method,
                        "status": result.status,
                        "newton_iterations": result.newton_iterations,
                        "total_cg_iterations": sum(result.cg_iterations),
                        "cg_iterations_per_step": " ".join(map(str, result.cg_iterations)),
                        "relative_nonlinear_residual": result.residual_norms[-1]
                        / result.residual_norms[0],
                        "max_u": float(result.u.max()),
                        "total_median_s": statistics.median(times),
                        "total_min_s": min(times),
                        "total_max_s": max(times),
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def plot(rows: list[dict], path: Path) -> None:
    labels = {
        "none": "no preconditioner",
        "jacobi": "Jacobi",
        "mg": "multigrid, rebuilt each step",
        "mg_fixed": "multigrid, built once",
    }
    styles = {"none": "o-", "jacobi": "x--", "mg": "s-", "mg_fixed": "^--"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method in PRECONDITIONERS:
        selected = [r for r in rows if r["lambda"] == 6.0 and r["method"] == method]
        x = [r["n"] for r in selected]
        axes[0].plot(x, [r["total_cg_iterations"] for r in selected], styles[method], label=labels[method])
        axes[1].plot(x, [1000 * r["total_median_s"] for r in selected], styles[method], label=labels[method])
    axes[0].set_ylabel("total CG iterations")
    axes[1].set_ylabel("total time (ms)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(GRIDS, [str(n) for n in GRIDS])
        ax.set_xlabel("grid points per side")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Newton-CG on the Bratu problem, lambda = 6")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    results = Path("results")
    write_csv(results / "multigrid_linear.csv", run_linear())
    bratu = run_bratu()
    write_csv(results / "bratu_newton_krylov.csv", bratu)
    plot(bratu, Path("figures/bratu_newton_krylov.png"))
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "repeats": REPEATS,
    }
    path = results / "bratu_environment.json"
    path.write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

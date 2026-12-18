"""Generate publication-quality plots from SparseSolveBench CSV/JSON outputs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLE = {
    "none": {"label": "None (unpreconditioned)", "color": "#1f77b4", "marker": "o", "ls": "-"},
    "jacobi": {"label": "Jacobi", "color": "#ff7f0e", "marker": "s", "ls": "--"},
    "ilu_loose": {"label": "ILU (drop_tol=1e-2, fill=10)", "color": "#2ca02c", "marker": "^", "ls": "-"},
    "ilu_tight": {"label": "ILU (drop_tol=1e-4, fill=20)", "color": "#d62728", "marker": "D", "ls": "-"},
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _load_rows(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in ("grid_n", "n_dof", "nnz", "maxiter", "n_repeats"):
                row[k] = int(row[k])
            for k in ("iterations", "outer_cycles", "restarts", "restart", "factor_nnz"):
                if k in row:
                    row[k] = int(row[k]) if row[k] not in ("", "None") else None
            for k in (
                "h",
                "rtol",
                "atol",
                "drop_tol",
                "fill_factor",
                "rel_true_residual",
                "rel_solution_error",
                "fill_ratio",
                "setup_time_median_s",
                "setup_time_min_s",
                "solve_time_median_s",
                "solve_time_min_s",
                "total_time_median_s",
                "cell_peclet",
            ):
                row[k] = float(row[k]) if row[k] not in ("", "None") else None
            rows.append(row)
    return rows


def _plot_poisson(rows: list[dict], out_dir: Path) -> None:
    p_rows = [r for r in rows if r["family"] == "poisson"]
    if not p_rows:
        return
    by_pc = defaultdict(list)
    for r in p_rows:
        by_pc[r["preconditioner"]].append(r)

    # 1. Runtime vs problem size
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for pc in ("none", "jacobi"):
        pts = sorted(by_pc.get(pc, []), key=lambda r: r["n_dof"])
        if not pts:
            continue
        st = STYLE[pc]
        xs = [r["n_dof"] for r in pts]
        ys = [r["total_time_median_s"] * 1e3 for r in pts]
        ax.loglog(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=1.8)
    ax.set_xlabel("Degrees of freedom $N = n^2$")
    ax.set_ylabel("Median total time (ms)")
    ax.set_title("2D Poisson (CG, rtol=1e-8): Total Runtime vs Problem Size")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "poisson_runtime.png")
    plt.close(fig)

    # 2. Iterations vs problem size (with O(sqrt(N)) reference)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for pc in ("none", "jacobi"):
        pts = sorted(by_pc.get(pc, []), key=lambda r: r["n_dof"])
        if not pts:
            continue
        st = STYLE[pc]
        xs = [r["n_dof"] for r in pts]
        ys = [r["iterations"] for r in pts]
        ax.loglog(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=1.8)
    base_pts = sorted(by_pc.get("none", []), key=lambda r: r["n_dof"])
    if base_pts:
        xs = np.array([r["n_dof"] for r in base_pts], dtype=float)
        ref = base_pts[-1]["iterations"] * np.sqrt(xs / xs[-1]) * 1.18
        ax.loglog(xs, ref, ":", color="0.45", linewidth=1.2, label=r"$\mathcal{O}(N^{1/2})$ reference")
    ax.set_xlabel("Degrees of freedom $N = n^2$")
    ax.set_ylabel("CG iterations")
    ax.set_title("2D Poisson (CG, rtol=1e-8): Iterations vs Problem Size")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "poisson_iterations.png")
    plt.close(fig)


def _plot_convdiff_scaling(rows: list[dict], out_dir: Path) -> None:
    families = [
        ("convdiff_upwind_mod", r"Upwind, $\varepsilon = 0.05$"),
        ("convdiff_upwind_strong", r"Upwind, $\varepsilon = 0.005$"),
    ]
    present = [(f, title) for f, title in families if any(r["family"] == f for r in rows)]
    if not present:
        return

    # Runtime (total median time)
    fig, axes = plt.subplots(1, len(present), figsize=(6.0 * len(present), 4.2), sharey=True)
    if len(present) == 1:
        axes = [axes]
    for ax, (fam, title) in zip(axes, present):
        f_rows = [r for r in rows if r["family"] == fam]
        by_pc = defaultdict(list)
        for r in f_rows:
            by_pc[r["preconditioner"]].append(r)
        for pc in ("none", "jacobi", "ilu_loose", "ilu_tight"):
            pts = sorted(
                [r for r in by_pc.get(pc, []) if r["total_time_median_s"] is not None],
                key=lambda r: r["n_dof"],
            )
            if not pts:
                continue
            st = STYLE[pc]
            xs = [r["n_dof"] for r in pts]
            ys = [r["total_time_median_s"] * 1e3 for r in pts]
            ax.loglog(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=1.8)
            for r in pts:
                if r["status"] != "converged":
                    ax.plot(r["n_dof"], r["total_time_median_s"] * 1e3, marker="x", color="black", markersize=8, mew=1.8)
        ax.set_xlabel("Degrees of freedom $N = n^2$")
        ax.set_title(title)
    axes[0].set_ylabel("Median total time: setup + solve (ms)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("2D Convection-Diffusion (GMRES(50), rtol=1e-8): Total Runtime", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "convdiff_runtime.png", bbox_inches="tight")
    plt.close(fig)

    # Iterations (inner Arnoldi steps)
    fig, axes = plt.subplots(1, len(present), figsize=(6.0 * len(present), 4.2), sharey=True)
    if len(present) == 1:
        axes = [axes]
    for ax, (fam, title) in zip(axes, present):
        f_rows = [r for r in rows if r["family"] == fam]
        by_pc = defaultdict(list)
        for r in f_rows:
            by_pc[r["preconditioner"]].append(r)
        for pc in ("none", "jacobi", "ilu_loose", "ilu_tight"):
            pts = sorted(
                [r for r in by_pc.get(pc, []) if r["iterations"] is not None],
                key=lambda r: r["n_dof"],
            )
            if not pts:
                continue
            st = STYLE[pc]
            xs = [r["n_dof"] for r in pts]
            ys = [r["iterations"] for r in pts]
            ax.loglog(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=1.8)
            for r in pts:
                if r["status"] != "converged":
                    ax.plot(r["n_dof"], r["iterations"], marker="x", color="black", markersize=8, mew=1.8)
        ax.set_xlabel("Degrees of freedom $N = n^2$")
        ax.set_title(title)
    axes[0].set_ylabel("Inner GMRES iterations")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("2D Convection-Diffusion (GMRES(50), rtol=1e-8): Iterations", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "convdiff_iterations.png", bbox_inches="tight")
    plt.close(fig)


def _plot_convdiff_breakdown(rows: list[dict], out_dir: Path) -> None:
    """Stacked bar chart comparing setup vs solve time at smallest and largest grid."""
    fam = "convdiff_upwind_mod"
    f_rows = [r for r in rows if r["family"] == fam and r["total_time_median_s"] is not None]
    if not f_rows:
        return
    grids = sorted({r["grid_n"] for r in f_rows})
    if len(grids) >= 2:
        chosen = [grids[0], grids[len(grids) // 2], grids[-1]]
    else:
        chosen = grids
    chosen = list(dict.fromkeys(chosen))

    pcs = ["none", "jacobi", "ilu_loose", "ilu_tight"]
    short_labels = ["None", "Jacobi", "ILU\n(1e-2, 10)", "ILU\n(1e-4, 20)"]

    fig, axes = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 4.0))
    if len(chosen) == 1:
        axes = [axes]
    for ax, n in zip(axes, chosen):
        sub = {r["preconditioner"]: r for r in f_rows if r["grid_n"] == n}
        setup_ms = [sub[p]["setup_time_median_s"] * 1e3 if p in sub else 0.0 for p in pcs]
        solve_ms = [sub[p]["solve_time_median_s"] * 1e3 if p in sub else 0.0 for p in pcs]
        x = np.arange(len(pcs))
        ax.bar(x, setup_ms, label="Setup time", color="#4c72b0")
        ax.bar(x, solve_ms, bottom=setup_ms, label="Solve time", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        ax.set_title(f"$n = {n}$ ($N = {n*n:,}$)")
        ax.set_ylabel("Median time (ms)")
    axes[0].legend(frameon=False)
    fig.suptitle(r"Setup vs Solve Time Breakdown (Upwind, $\varepsilon = 0.05$, GMRES(50))", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "convdiff_time_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def _plot_convergence(traces: list[dict], out_dir: Path) -> None:
    if not traces:
        return

    # Poisson convergence
    p_traces = [t for t in traces if t["family"] == "poisson"]
    if p_traces:
        grid_n = p_traces[0]["grid_n"]
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for t in p_traces:
            st = STYLE.get(t["preconditioner"], {"label": t["preconditioner"], "color": "black", "ls": "-"})
            ys = np.maximum(np.asarray(t["values"], dtype=float), 1e-16)
            xs = np.arange(1, len(ys) + 1)
            ax.semilogy(xs, ys, label=st["label"], color=st["color"], linestyle=st["ls"], linewidth=1.6)
        ax.axhline(1e-8, color="0.5", linestyle=":", linewidth=1.0, label="rtol = 1e-8")
        ax.set_xlabel("CG iteration")
        ax.set_ylabel(r"True relative residual $\|b - A x_k\|_2 / \|b\|_2$")
        ax.set_title(f"2D Poisson Convergence History ($n = {grid_n}$, $N = {grid_n*grid_n:,}$)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "poisson_convergence.png")
        plt.close(fig)

    # Convection-diffusion convergence
    cd_fams = [
        ("convdiff_upwind_mod", r"Upwind, $\varepsilon = 0.05$"),
        ("convdiff_upwind_strong", r"Upwind, $\varepsilon = 0.005$"),
    ]
    present = [(f, lbl) for f, lbl in cd_fams if any(t["family"] == f for t in traces)]
    if present:
        fig, axes = plt.subplots(1, len(present), figsize=(6.0 * len(present), 4.0), sharey=True)
        if len(present) == 1:
            axes = [axes]
        for ax, (fam, lbl) in zip(axes, present):
            f_traces = [t for t in traces if t["family"] == fam]
            grid_n = f_traces[0]["grid_n"]
            for t in f_traces:
                st = STYLE.get(t["preconditioner"], {"label": t["preconditioner"], "color": "black", "ls": "-"})
                ys = np.maximum(np.asarray(t["values"], dtype=float), 1e-16)
                xs = np.arange(1, len(ys) + 1)
                ax.semilogy(xs, ys, label=st["label"], color=st["color"], linestyle=st["ls"], linewidth=1.6)
            ax.axhline(1e-8, color="0.5", linestyle=":", linewidth=1.0, label="rtol = 1e-8")
            ax.set_xlabel("Inner GMRES iteration")
            ax.set_title(f"{lbl} ($n = {grid_n}$, $N = {grid_n*grid_n:,}$)")
        axes[0].set_ylabel(r"SciPy $\mathrm{pr\_norm} = \|M(b - Ax_k)\|_2 / \|b\|_2$")
        axes[0].legend(frameon=False)
        fig.suptitle("2D Convection-Diffusion GMRES(50) Convergence History", y=1.02)
        fig.tight_layout()
        fig.savefig(out_dir / "convdiff_convergence.png", bbox_inches="tight")
        plt.close(fig)


def generate_all_plots(
    csv_path: Path,
    traces_path: Path,
    out_dir: Path,
) -> None:
    """Read CSV and JSON results and write all figures to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    rows = _load_rows(csv_path)
    traces = json.loads(traces_path.read_text(encoding="utf-8")) if traces_path.exists() else []
    _plot_poisson(rows, out_dir)
    _plot_convdiff_scaling(rows, out_dir)
    _plot_convdiff_breakdown(rows, out_dir)
    _plot_convergence(traces, out_dir)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_all_plots(
        csv_path=root / "results" / "benchmark_results.csv",
        traces_path=root / "results" / "convergence_traces.json",
        out_dir=root / "figures",
    )

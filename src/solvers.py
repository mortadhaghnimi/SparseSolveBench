"""Unified CG and GMRES wrappers with verified iteration counting and timing.

SciPy 1.18+ callback and stopping semantics (verified against SciPy source and tests):
- ``scipy.sparse.linalg.cg`` invokes ``callback(xk)`` once per CG iteration
  (0 times if ``x0`` already satisfies ``||r||_2 < max(rtol * ||b||_2, atol)``).
  Its stopping test checks the recursively updated residual ``r`` with ``<``.
- ``scipy.sparse.linalg.gmres`` with ``callback_type='pr_norm'`` invokes
  ``callback(presid / ||b||_2)`` once per *inner* Arnoldi iteration, while
  ``maxiter`` counts *outer* cycles (matching the no-callback behavior). Note
  that ``pr_norm`` divides the preconditioned residual norm ``||M(b - A x_k)||_2``
  by the *unpreconditioned* ``||b||_2``, not ``||M b||_2``. Using
  ``callback_type='legacy'`` is avoided because it alters ``maxiter`` semantics
  to count inner iterations.
- ``gmres`` uses left preconditioning and an adaptive inner tolerance ``ptol``;
  final convergence is checked against the recomputed true residual
  ``||b - A x||_2 <= max(rtol * ||b||_2, atol)``. Because an inner cycle can exit
  early when ``presid <= ptol`` yet fail the outer true-residual check, the true
  number of outer cycles can exceed ``ceil(iterations / restart)``. We therefore
  measure ``outer_cycles`` directly via ``callback_type='x'`` (instead of
  estimating it) and compute ``restarts = max(0, outer_cycles - 1)``.
- We always compute and verify the true relative residual ``||b - A x||_2 / ||b||_2``
  post-solve.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg, gmres

from .preconditioners import PreconditionerSpec, build_preconditioner
from .problems import LinearSystem


SolverName = Literal["cg", "gmres"]


@dataclass(frozen=True)
class SolveOutcome:
    """Result of a single diagnostic solve (with iteration counting)."""

    solution: np.ndarray
    status: str  # "converged", "converged_inexact_residual", "maxiter", "breakdown", "error"
    info: int
    iterations: int  # CG iterations or GMRES inner Arnoldi iterations
    outer_cycles: int | None  # Actual GMRES outer cycles (measured via callback_type='x')
    restarts: int | None  # Actual GMRES restarts = max(0, outer_cycles - 1)
    rel_true_residual: float
    rel_solution_error: float | None
    residual_history: list[float] | None
    residual_history_type: str | None
    error_message: str | None = None


@dataclass(frozen=True)
class BenchmarkRecord:
    """Full timing and accuracy record for one (problem, solver, preconditioner)."""

    problem: str
    family: str
    grid_n: int
    n_dof: int
    nnz: int
    h: float
    solver: str
    preconditioner: str
    drop_tol: float | None
    fill_factor: float | None
    rtol: float
    atol: float
    restart: int | None
    maxiter: int
    status: str
    iterations: int | None
    outer_cycles: int | None
    restarts: int | None
    rel_true_residual: float | None
    rel_solution_error: float | None
    factor_nnz: int | None
    fill_ratio: float | None
    setup_time_median_s: float | None
    setup_time_min_s: float | None
    solve_time_median_s: float | None
    solve_time_min_s: float | None
    total_time_median_s: float | None
    n_repeats: int
    error_message: str | None
    cell_peclet: float | None


def relative_true_residual(A: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    """Compute ||b - A x||_2 / ||b||_2 (returns 0.0 if ||b||_2 == 0 and ||r||_2 == 0)."""
    b_norm = float(np.linalg.norm(b))
    r_norm = float(np.linalg.norm(b - A @ x))
    if b_norm == 0.0:
        return 0.0 if r_norm == 0.0 else float("inf")
    return r_norm / b_norm


def relative_error(x: np.ndarray, x_exact: np.ndarray) -> float:
    """Compute ||x - x_exact||_2 / ||x_exact||_2."""
    denom = float(np.linalg.norm(x_exact))
    num = float(np.linalg.norm(x - x_exact))
    if denom == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / denom


def _invoke_solver_untimed(
    solver: SolverName,
    A: sp.csr_matrix,
    b: np.ndarray,
    M: LinearOperator | None,
    rtol: float,
    atol: float,
    maxiter: int,
    restart: int,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Run SciPy CG or GMRES without any Python callback."""
    if solver == "cg":
        return cg(A, b, x0=x0, rtol=rtol, atol=atol, maxiter=maxiter, M=M)
    if solver == "gmres":
        return gmres(
            A,
            b,
            x0=x0,
            rtol=rtol,
            atol=atol,
            restart=restart,
            maxiter=maxiter,
            M=M,
        )
    raise ValueError(f"Unknown solver: {solver!r}")


def solve_diagnostic(
    solver: SolverName,
    A: sp.csr_matrix,
    b: np.ndarray,
    M: LinearOperator | None = None,
    u_exact: np.ndarray | None = None,
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxiter: int = 2000,
    restart: int = 50,
    record_history: bool = False,
    x0: np.ndarray | None = None,
) -> SolveOutcome:
    """Run one diagnostic solve capturing exact iteration count and optional history."""
    b_norm = float(np.linalg.norm(b))
    history: list[float] | None = [] if record_history else None
    hist_type: str | None = None
    count = 0

    try:
        if solver == "cg":
            hist_type = "true_relative_residual" if record_history else None

            def cb_cg(xk: np.ndarray) -> None:
                nonlocal count
                count += 1
                if history is not None:
                    r_norm = float(np.linalg.norm(b - A @ xk))
                    history.append(r_norm / b_norm if b_norm > 0.0 else r_norm)

            x, info = cg(
                A,
                b,
                x0=x0,
                rtol=rtol,
                atol=atol,
                maxiter=maxiter,
                M=M,
                callback=cb_cg,
            )
            outer_cycles = None
            restarts = None
        elif solver == "gmres":
            hist_type = "scipy_pr_norm_over_bnrm2" if record_history else None

            def cb_gmres(pr_norm: float) -> None:
                nonlocal count
                count += 1
                if history is not None:
                    history.append(float(pr_norm))

            x, info = gmres(
                A,
                b,
                x0=x0,
                rtol=rtol,
                atol=atol,
                restart=restart,
                maxiter=maxiter,
                M=M,
                callback=cb_gmres,
                callback_type="pr_norm",
            )
            if count == 0:
                outer_cycles = 0
                restarts = 0
            elif info > 0:
                outer_cycles = int(info)
                restarts = max(0, outer_cycles - 1)
            else:
                # SciPy's gmres only accepts one callback_type per call; run a
                # separate untimed deterministic pass with callback_type='x' to
                # measure exact outer cycles (accounting for early ptol exits).
                oc = 0

                def cb_outer(_xk: np.ndarray) -> None:
                    nonlocal oc
                    oc += 1

                gmres(
                    A,
                    b,
                    x0=x0,
                    rtol=rtol,
                    atol=atol,
                    restart=restart,
                    maxiter=maxiter,
                    M=M,
                    callback=cb_outer,
                    callback_type="x",
                )
                outer_cycles = oc
                restarts = max(0, outer_cycles - 1)
        else:
            raise ValueError(f"Unknown solver: {solver!r}")
    except Exception as exc:
        return SolveOutcome(
            solution=np.zeros_like(b),
            status="error",
            info=-1,
            iterations=count,
            outer_cycles=None,
            restarts=None,
            rel_true_residual=float("nan"),
            rel_solution_error=None,
            residual_history=history,
            residual_history_type=hist_type,
            error_message=f"{type(exc).__name__}: {exc}",
        )

    rel_res = relative_true_residual(A, x, b)
    rel_err = relative_error(x, u_exact) if u_exact is not None else None
    tol_rel = max(rtol, atol / b_norm) if b_norm > 0.0 else atol
    if info == 0 and np.isfinite(rel_res):
        status = "converged" if rel_res <= tol_rel else "converged_inexact_residual"
    elif info > 0:
        status = "maxiter"
    else:
        status = "breakdown"

    return SolveOutcome(
        solution=x,
        status=status,
        info=int(info),
        iterations=count,
        outer_cycles=outer_cycles,
        restarts=restarts,
        rel_true_residual=rel_res,
        rel_solution_error=rel_err,
        residual_history=history,
        residual_history_type=hist_type,
    )


def benchmark_configuration(
    system: LinearSystem,
    solver: SolverName,
    precond_spec: PreconditionerSpec,
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxiter: int = 2000,
    restart: int = 50,
    n_warmup: int = 1,
    n_repeats: int = 5,
    record_history: bool = False,
) -> tuple[BenchmarkRecord, dict | None]:
    """Benchmark preconditioner setup and solve separately using median timings.

    For ILU, the setup phase starts from the assembled CSR matrix and includes
    the CSC conversion required by SciPy's SuperLU wrapper (``spilu``), so
    reported setup time reflects the end-to-end cost paid by a CSR caller.
    Timed solve repetitions execute without a Python callback to avoid
    polluting wall-clock measurements. ``total_time_median_s`` is computed as
    ``setup_time_median_s + solve_time_median_s`` (the sum of two independently
    timed medians, not the median of paired sums).
    """
    if solver == "cg":
        if not system.is_symmetric_expected:
            raise ValueError(
                f"CG requires an SPD system, but {system.name!r} is marked nonsymmetric."
            )
        if precond_spec.kind == "ilu":
            raise ValueError(
                "CG requires a symmetric positive definite preconditioner; general ILU is nonsymmetric."
            )

    A = system.matrix
    b = system.rhs
    cell_pe = system.metadata.get("cell_peclet")
    cell_pe_val = float(cell_pe) if isinstance(cell_pe, (int, float)) else None

    # Probe preconditioner build once to catch failures cleanly.
    built = build_preconditioner(A, precond_spec)
    if not built.success:
        rec = BenchmarkRecord(
            problem=system.name,
            family=system.family,
            grid_n=system.grid_n,
            n_dof=system.n_dof,
            nnz=system.nnz,
            h=system.h,
            solver=solver,
            preconditioner=precond_spec.name,
            drop_tol=precond_spec.drop_tol,
            fill_factor=precond_spec.fill_factor,
            rtol=rtol,
            atol=atol,
            restart=restart if solver == "gmres" else None,
            maxiter=maxiter,
            status="precond_failed",
            iterations=None,
            outer_cycles=None,
            restarts=None,
            rel_true_residual=None,
            rel_solution_error=None,
            factor_nnz=None,
            fill_ratio=None,
            setup_time_median_s=None,
            setup_time_min_s=None,
            solve_time_median_s=None,
            solve_time_min_s=None,
            total_time_median_s=None,
            n_repeats=n_repeats,
            error_message=built.error_message,
            cell_peclet=cell_pe_val,
        )
        return rec, None

    # Diagnostic pass (captures exact iteration count, accuracy, optional trace).
    diag = solve_diagnostic(
        solver=solver,
        A=A,
        b=b,
        M=built.operator,
        u_exact=system.u_exact,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        restart=restart,
        record_history=record_history,
    )

    # If the solver failed to converge (hit maxiter), limit timed repetitions to 1
    # so stalled runs do not dominate benchmark wall-clock time.
    effective_repeats = 1 if diag.status == "maxiter" else n_repeats
    effective_warmup = 0 if diag.status == "maxiter" else n_warmup

    # Warm-up passes (untimed, no callback).
    for _ in range(effective_warmup):
        if precond_spec.kind != "none":
            w_built = build_preconditioner(A, precond_spec)
            M_w = w_built.operator
        else:
            M_w = None
        _invoke_solver_untimed(solver, A, b, M_w, rtol, atol, maxiter, restart)

    # Timed preconditioner setup repetitions.
    setup_times: list[float] = []
    for _ in range(effective_repeats):
        t0 = time.perf_counter()
        _ = build_preconditioner(A, precond_spec)
        setup_times.append(time.perf_counter() - t0)

    # Timed solve repetitions (no callback overhead).
    M = built.operator
    solve_times: list[float] = []
    for _ in range(effective_repeats):
        t0 = time.perf_counter()
        _invoke_solver_untimed(solver, A, b, M, rtol, atol, maxiter, restart)
        solve_times.append(time.perf_counter() - t0)

    setup_med = statistics.median(setup_times)
    solve_med = statistics.median(solve_times)

    rec = BenchmarkRecord(
        problem=system.name,
        family=system.family,
        grid_n=system.grid_n,
        n_dof=system.n_dof,
        nnz=system.nnz,
        h=system.h,
        solver=solver,
        preconditioner=precond_spec.name,
        drop_tol=precond_spec.drop_tol,
        fill_factor=precond_spec.fill_factor,
        rtol=rtol,
        atol=atol,
        restart=restart if solver == "gmres" else None,
        maxiter=maxiter,
        status=diag.status,
        iterations=diag.iterations,
        outer_cycles=diag.outer_cycles,
        restarts=diag.restarts,
        rel_true_residual=diag.rel_true_residual,
        rel_solution_error=diag.rel_solution_error,
        factor_nnz=built.factor_nnz,
        fill_ratio=built.fill_ratio,
        setup_time_median_s=setup_med,
        setup_time_min_s=min(setup_times),
        solve_time_median_s=solve_med,
        solve_time_min_s=min(solve_times),
        total_time_median_s=setup_med + solve_med,
        n_repeats=effective_repeats,
        error_message=diag.error_message,
        cell_peclet=cell_pe_val,
    )

    trace = None
    if record_history and diag.residual_history is not None:
        trace = {
            "problem": system.name,
            "family": system.family,
            "grid_n": system.grid_n,
            "n_dof": system.n_dof,
            "solver": solver,
            "preconditioner": precond_spec.name,
            "status": diag.status,
            "history_type": diag.residual_history_type,
            "values": diag.residual_history,
        }
    return rec, trace

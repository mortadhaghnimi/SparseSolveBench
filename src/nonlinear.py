"""Newton-Krylov solver for the 2D Bratu problem.

The equation is -Laplacian(u) - lam * exp(u) = f on the unit square, with u = 0
on the boundary. With f = 0 it has solutions only up to lam of about 6.81.

Each Newton step solves J(u) d = -F(u) with CG, where
F(u) = A u - lam * exp(u) - f and J(u) = A - lam * diag(exp(u)).
J is symmetric, and positive definite on the lower solution branch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

from .multigrid import Multigrid
from .problems import build_poisson_2d

PRECONDITIONERS = ("none", "jacobi", "mg", "mg_fixed")


@dataclass
class NewtonResult:
    """Solution and history of one nonlinear solve."""

    u: np.ndarray
    status: str  # converged, max_newton, linear_failed, line_search_failed
    residual_norms: list[float] = field(default_factory=list)
    cg_iterations: list[int] = field(default_factory=list)
    step_lengths: list[float] = field(default_factory=list)

    @property
    def newton_iterations(self) -> int:
        return len(self.step_lengths)


def bratu_residual(A: sp.spmatrix, u: np.ndarray, lam: float, f: np.ndarray) -> np.ndarray:
    return A @ u - lam * np.exp(u) - f


def bratu_jacobian(A: sp.spmatrix, u: np.ndarray, lam: float) -> sp.csr_matrix:
    return (A - sp.diags(lam * np.exp(u))).tocsr()


def solve_bratu(
    n: int,
    lam: float,
    preconditioner: str = "mg",
    f: np.ndarray | None = None,
    newton_rtol: float = 1e-9,
    linear_rtol: float = 1e-6,
    max_newton: int = 20,
    max_cg: int = 5000,
) -> NewtonResult:
    """Solve the Bratu problem on an n x n interior grid, starting from u = 0.

    preconditioner:
      none      plain CG
      jacobi    diagonal of the current Jacobian
      mg        multigrid rebuilt from the Jacobian at every Newton step
      mg_fixed  multigrid built once from the Laplacian and reused
    """
    if preconditioner not in PRECONDITIONERS:
        raise ValueError(f"preconditioner must be one of {PRECONDITIONERS}")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and nonnegative")

    A = build_poisson_2d(n).matrix
    source = np.zeros(n * n) if f is None else np.asarray(f, dtype=np.float64)
    u = np.zeros(n * n)
    F = bratu_residual(A, u, lam, source)
    norm = float(np.linalg.norm(F))
    target = newton_rtol * norm
    result = NewtonResult(u=u, status="max_newton", residual_norms=[norm])
    if norm == 0.0:
        result.status = "converged"
        return result
    fixed = Multigrid(A, n).as_operator() if preconditioner == "mg_fixed" else None

    for _ in range(max_newton):
        J = bratu_jacobian(A, u, lam)
        try:
            M = fixed if preconditioner == "mg_fixed" else _build(J, n, preconditioner)
        except (ValueError, np.linalg.LinAlgError):
            result.status = "linear_failed"  # Jacobian is not positive definite
            return result

        count = 0

        def callback(_: np.ndarray) -> None:
            nonlocal count
            count += 1

        step, info = cg(J, -F, M=M, rtol=linear_rtol, atol=0.0, maxiter=max_cg, callback=callback)
        result.cg_iterations.append(count)
        if info != 0 or not np.all(np.isfinite(step)):
            result.status = "linear_failed"
            return result

        # Halve the step until the nonlinear residual decreases enough.
        t = 1.0
        while True:
            with np.errstate(over="ignore", invalid="ignore"):
                u_new = u + t * step
                F_new = bratu_residual(A, u_new, lam, source)
                norm_new = float(np.linalg.norm(F_new))
            if np.isfinite(norm_new) and norm_new <= (1.0 - 1e-4 * t) * norm:
                break
            t *= 0.5
            if t < 1e-6:
                result.status = "line_search_failed"
                return result

        u, F, norm = u_new, F_new, norm_new
        result.u = u
        result.residual_norms.append(norm)
        result.step_lengths.append(t)
        if norm <= target:
            result.status = "converged"
            return result
    return result


def _build(J: sp.csr_matrix, n: int, preconditioner: str) -> LinearOperator | None:
    if preconditioner == "none":
        return None
    if preconditioner == "jacobi":
        diagonal = J.diagonal()
        if np.any(diagonal <= 0.0):
            raise ValueError("Jacobian has a nonpositive diagonal entry")
        return LinearOperator(J.shape, matvec=lambda x: x / diagonal, dtype=np.float64)
    return Multigrid(J, n).as_operator()

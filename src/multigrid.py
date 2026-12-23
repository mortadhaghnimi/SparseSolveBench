"""Geometric multigrid V-cycle for 2D grids, for use as a CG preconditioner.

One V-cycle does three things:
1. smooth the error with damped Jacobi (removes the oscillating part),
2. solve for the remaining smooth error on a grid with half the points per side,
3. smooth again.

Coarse operators are Galerkin products P^T A P, so the same code works for the
Laplacian, variable coefficients, and the Jacobian of a nonlinear problem.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator


def interpolation_1d(n_fine: int) -> sp.csr_matrix:
    """Linear interpolation from (n_fine - 1) / 2 to n_fine interior points."""
    if n_fine < 3 or n_fine % 2 == 0:
        raise ValueError(f"n_fine must be odd and at least 3, got {n_fine}")
    n_coarse = (n_fine - 1) // 2
    j = np.arange(n_coarse)
    center = 2 * j + 1  # fine index of coarse point j
    rows = np.concatenate([center - 1, center, center + 1])
    cols = np.concatenate([j, j, j])
    vals = np.repeat([0.5, 1.0, 0.5], n_coarse)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_fine, n_coarse))


class Multigrid:
    """Symmetric V-cycle for an SPD matrix on an n x n interior grid.

    n must be 2**k - 1 so that every coarse grid point is also a fine grid point.
    """

    def __init__(
        self,
        A: sp.spmatrix,
        n: int,
        smoothing_steps: int = 1,
        omega: float = 0.8,
        coarsest_n: int = 7,
    ) -> None:
        if n < 1 or (n + 1) & n:
            raise ValueError(f"n must be 2**k - 1, got {n}")
        if A.shape != (n * n, n * n):
            raise ValueError(f"matrix shape {A.shape} does not match an {n} x {n} grid")
        if smoothing_steps < 1:
            raise ValueError("smoothing_steps must be at least 1")
        if coarsest_n < 1:
            raise ValueError("coarsest_n must be at least 1")

        self.smoothing_steps = smoothing_steps
        self.matrices = [sp.csr_matrix(A, dtype=np.float64)]
        self.prolongations: list[sp.csr_matrix] = []
        while n > coarsest_n:
            P1 = interpolation_1d(n)
            P = sp.kron(P1, P1, format="csr")
            self.prolongations.append(P)
            self.matrices.append((P.T @ self.matrices[-1] @ P).tocsr())
            n = (n - 1) // 2
        self.restrictions = [P.T.tocsr() for P in self.prolongations]

        self.weights = []
        for matrix in self.matrices[:-1]:
            diagonal = matrix.diagonal()
            if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
                raise ValueError("multigrid needs a positive, finite diagonal")
            self.weights.append(omega / diagonal)
        # Raises numpy.linalg.LinAlgError if the coarsest matrix is not SPD.
        self.coarse_factor = cho_factor(self.matrices[-1].toarray())

    @property
    def operator_complexity(self) -> float:
        """Stored nonzeros on all levels divided by those of the finest matrix."""
        return sum(m.nnz for m in self.matrices) / self.matrices[0].nnz

    def cycle(self, b: np.ndarray, level: int = 0) -> np.ndarray:
        """Apply one V-cycle to A x = b, starting from x = 0."""
        if level == len(self.matrices) - 1:
            return cho_solve(self.coarse_factor, b)
        A, weight = self.matrices[level], self.weights[level]
        x = weight * b
        for _ in range(self.smoothing_steps - 1):
            x += weight * (b - A @ x)
        coarse_residual = self.restrictions[level] @ (b - A @ x)
        x += self.prolongations[level] @ self.cycle(coarse_residual, level + 1)
        for _ in range(self.smoothing_steps):
            x += weight * (b - A @ x)
        return x

    def as_operator(self) -> LinearOperator:
        """Return the V-cycle as an operator approximating the inverse of A."""
        return LinearOperator(
            self.matrices[0].shape,
            matvec=lambda b: self.cycle(np.ravel(b)),
            dtype=np.float64,
        )

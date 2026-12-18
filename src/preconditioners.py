"""Preconditioner builders with explicit failure handling and metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, spilu


@dataclass(frozen=True)
class PreconditionerSpec:
    """Configuration for a preconditioner."""

    name: str
    kind: str  # "none", "jacobi", "ilu"
    drop_tol: float | None = None
    fill_factor: float | None = None


@dataclass(frozen=True)
class BuiltPreconditioner:
    """Result of attempting to construct a preconditioner."""

    spec: PreconditionerSpec
    operator: LinearOperator | None
    success: bool
    error_message: str | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None


def build_preconditioner(
    A: sp.spmatrix,
    spec: PreconditionerSpec,
    A_csc: sp.csc_matrix | None = None,
) -> BuiltPreconditioner:
    """Construct a preconditioner operator M approximating A^{-1}.

    Parameters
    ----------
    A : sp.spmatrix
        System matrix (typically CSR).
    spec : PreconditionerSpec
        Preconditioner specification.
    A_csc : sp.csc_matrix, optional
        Pre-converted CSC view of A for ILU, avoiding repeated conversion overhead
        when benchmarking setup or matching SuperLU's native format.
    """
    n = A.shape[0]
    if spec.kind == "none":
        return BuiltPreconditioner(spec=spec, operator=None, success=True)

    if spec.kind == "jacobi":
        diag = np.asarray(A.diagonal(), dtype=np.float64)
        if np.any(diag == 0.0) or not np.all(np.isfinite(diag)):
            return BuiltPreconditioner(
                spec=spec,
                operator=None,
                success=False,
                error_message="Jacobi failed: zero or non-finite diagonal entry.",
            )
        inv_diag = 1.0 / diag
        op = LinearOperator(
            shape=(n, n),
            matvec=lambda x: inv_diag * x,
            dtype=np.float64,
        )
        return BuiltPreconditioner(
            spec=spec,
            operator=op,
            success=True,
            factor_nnz=n,
            fill_ratio=float(n) / max(1, int(A.nnz)),
        )

    if spec.kind == "ilu":
        drop_tol = 1e-4 if spec.drop_tol is None else float(spec.drop_tol)
        fill_factor = 10.0 if spec.fill_factor is None else float(spec.fill_factor)
        try:
            mat_csc = A_csc if A_csc is not None else A.tocsc()
            ilu = spilu(mat_csc, drop_tol=drop_tol, fill_factor=fill_factor)
            factor_nnz = int(ilu.nnz)
            op = LinearOperator(
                shape=(n, n),
                matvec=ilu.solve,
                dtype=np.float64,
            )
            return BuiltPreconditioner(
                spec=spec,
                operator=op,
                success=True,
                factor_nnz=factor_nnz,
                fill_ratio=float(factor_nnz) / max(1, int(A.nnz)),
            )
        except (RuntimeError, ValueError, MemoryError) as exc:
            return BuiltPreconditioner(
                spec=spec,
                operator=None,
                success=False,
                error_message=f"ILU failed ({type(exc).__name__}): {exc}",
            )

    raise ValueError(f"Unknown preconditioner kind: {spec.kind!r}")

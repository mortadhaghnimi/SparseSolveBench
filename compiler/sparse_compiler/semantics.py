"""Operation semantics, independent of storage and schedule."""

from __future__ import annotations

from dataclasses import dataclass

from sparse_compiler.errors import CompilerError
from sparse_compiler.types import ScalarType

SUPPORTED_OPERATIONS = ("spmv",)


@dataclass(frozen=True)
class SpmvSemantics:
    """y = A x for a sparse matrix A and dense vector x."""

    operation: str
    scalar: ScalarType
    nrows: int | None = None
    ncols: int | None = None

    def __post_init__(self) -> None:
        if self.operation not in SUPPORTED_OPERATIONS:
            raise CompilerError(
                f"unsupported operation '{self.operation}'; supported: {', '.join(SUPPORTED_OPERATIONS)}"
            )
        if (self.nrows is None) != (self.ncols is None):
            raise CompilerError("matrix dimensions must specify both nrows and ncols")
        if self.nrows is not None and (self.nrows < 0 or self.ncols < 0):
            raise CompilerError("matrix dimensions must be nonnegative")

    def summary(self) -> str:
        return "y[i] = sum_j A[i, j] * x[j]"

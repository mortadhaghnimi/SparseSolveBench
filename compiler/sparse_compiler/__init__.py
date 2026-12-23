"""SparseSolveBench sparse-operation compiler.

The public entry points are the Python API in ``sparse_compiler.api`` and the
textual DSL in ``sparse_compiler.dsl``. The existing
``scripts/generate_spmv_kernels.py`` helper remains a small fixed generator.
This package is the typed compiler pipeline.
"""

COMPILER_VERSION = "1.0.0"

from sparse_compiler.api import CompileResult, SpmvSpec, compile_spmv
from sparse_compiler.errors import CompilerError

__all__ = [
    "COMPILER_VERSION",
    "CompileResult",
    "CompilerError",
    "SpmvSpec",
    "compile_spmv",
]

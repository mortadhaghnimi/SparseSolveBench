"""Scalar, index, and storage type objects."""

from __future__ import annotations

from dataclasses import dataclass

from sparse_compiler.errors import CompilerError

SUPPORTED_SCALARS = ("fp32", "fp64")
SUPPORTED_INDEX_TYPES = ("int32",)
SUPPORTED_FORMATS = ("csr",)
SUPPORTED_INDEX_BASES = (0,)
CUDA_SCALAR = {"fp32": "float", "fp64": "double"}
CUDA_INDEX = {"int32": "int"}


@dataclass(frozen=True)
class ScalarType:
    name: str

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_SCALARS:
            raise CompilerError(
                f"unsupported scalar type '{self.name}'; supported: {', '.join(SUPPORTED_SCALARS)}"
            )

    @property
    def cuda_name(self) -> str:
        return CUDA_SCALAR[self.name]


@dataclass(frozen=True)
class IndexType:
    name: str
    bits: int

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_INDEX_TYPES:
            raise CompilerError(
                f"unsupported index type '{self.name}'; supported: {', '.join(SUPPORTED_INDEX_TYPES)}"
            )
        if self.bits != 32:
            raise CompilerError("this compiler currently emits 32-bit CSR indices")

    @property
    def cuda_name(self) -> str:
        return CUDA_INDEX[self.name]


@dataclass(frozen=True)
class StorageFormat:
    name: str
    index_base: int
    assume_sorted_columns: bool
    assume_unique_columns: bool

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_FORMATS:
            raise CompilerError(
                f"unsupported storage format '{self.name}'; supported: {', '.join(SUPPORTED_FORMATS)}"
            )
        if self.index_base not in SUPPORTED_INDEX_BASES:
            raise CompilerError(
                "invalid indexing assumption: CSR indices must be zero-based"
            )


def parse_index_type(name: str) -> IndexType:
    if name == "int32":
        return IndexType(name="int32", bits=32)
    raise CompilerError(
        f"unsupported index type '{name}'; supported: {', '.join(SUPPORTED_INDEX_TYPES)}"
    )

"""Typed IR for a scheduled CSR SpMV kernel."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from sparse_compiler.errors import CompilerError
from sparse_compiler.schedule import LaunchSchedule, validate_schedule
from sparse_compiler.semantics import SpmvSemantics
from sparse_compiler.types import IndexType, ScalarType, StorageFormat


@dataclass(frozen=True)
class KernelIR:
    compiler_version: str
    semantics: SpmvSemantics
    scalar: ScalarType
    index: IndexType
    storage: StorageFormat
    schedule: LaunchSchedule
    kernel_name: str

    def validate(self) -> None:
        if self.semantics.scalar != self.scalar:
            raise CompilerError("IR scalar type does not match operation semantics")
        validate_schedule(self.schedule)
        if not self.kernel_name.isidentifier():
            raise CompilerError(f"invalid kernel name '{self.kernel_name}'")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "compiler_version": self.compiler_version,
            "operation": {
                "name": self.semantics.operation,
                "expression": self.semantics.summary(),
                "nrows": self.semantics.nrows,
                "ncols": self.semantics.ncols,
            },
            "scalar": self.scalar.name,
            "index": {"name": self.index.name, "bits": self.index.bits},
            "storage": {
                "format": self.storage.name,
                "index_base": self.storage.index_base,
                "assume_sorted_columns": self.storage.assume_sorted_columns,
                "assume_unique_columns": self.storage.assume_unique_columns,
            },
            "schedule": asdict(self.schedule),
            "kernel_name": self.kernel_name,
        }

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

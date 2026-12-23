"""Python-facing declarative API."""

from __future__ import annotations

from dataclasses import dataclass

from sparse_compiler import COMPILER_VERSION
from sparse_compiler.emit import emit_from_ir, sha256_text
from sparse_compiler.errors import CompilerError
from sparse_compiler.ir import KernelIR
from sparse_compiler.lower_cuda import CudaKernel, kernel_name_for, lower_to_cuda
from sparse_compiler.schedule import LaunchSchedule, default_schedule
from sparse_compiler.semantics import SpmvSemantics
from sparse_compiler.types import ScalarType, StorageFormat, parse_index_type


@dataclass(frozen=True)
class SpmvSpec:
    scalar: str
    schedule: str
    operation: str = "spmv"
    index: str = "int32"
    fmt: str = "csr"
    lanes_per_row: int | None = None
    reduction: str | None = None
    block_size: int | None = None
    index_base: int = 0
    assume_sorted_columns: bool = False
    assume_unique_columns: bool = False
    kernel_name: str | None = None
    nrows: int | None = None
    ncols: int | None = None


@dataclass(frozen=True)
class CompileResult:
    spec: SpmvSpec
    ir: KernelIR
    cuda: CudaKernel
    cuda_source: str
    ir_dump: str
    sha256: str


def spec_to_ir(spec: SpmvSpec) -> KernelIR:
    scalar = ScalarType(spec.scalar)
    index = parse_index_type(spec.index)
    storage = StorageFormat(
        name=spec.fmt,
        index_base=spec.index_base,
        assume_sorted_columns=spec.assume_sorted_columns,
        assume_unique_columns=spec.assume_unique_columns,
    )
    semantics = SpmvSemantics(
        operation=spec.operation, scalar=scalar, nrows=spec.nrows, ncols=spec.ncols
    )
    schedule = default_schedule(spec.schedule, spec.lanes_per_row)
    lanes = schedule.lanes_per_row if spec.lanes_per_row is None else spec.lanes_per_row
    reduction = schedule.reduction if spec.reduction is None else spec.reduction
    block = schedule.block_size if spec.block_size is None else spec.block_size
    schedule = LaunchSchedule(
        kind=spec.schedule,
        lanes_per_row=lanes,
        reduction=reduction,
        block_size=block,
    )
    ir = KernelIR(
        compiler_version=COMPILER_VERSION,
        semantics=semantics,
        scalar=scalar,
        index=index,
        storage=storage,
        schedule=schedule,
        kernel_name=spec.kernel_name or "pending",
    )
    name = spec.kernel_name or kernel_name_for(ir)
    ir = KernelIR(
        compiler_version=COMPILER_VERSION,
        semantics=semantics,
        scalar=scalar,
        index=index,
        storage=storage,
        schedule=schedule,
        kernel_name=name,
    )
    ir.validate()
    return ir


def compile_spmv(spec: SpmvSpec) -> CompileResult:
    ir = spec_to_ir(spec)
    cuda = lower_to_cuda(ir)
    source = emit_from_ir([ir], COMPILER_VERSION)
    return CompileResult(
        spec=spec,
        ir=ir,
        cuda=cuda,
        cuda_source=source,
        ir_dump=ir.dumps(),
        sha256=sha256_text(source),
    )


def library_ir_modules() -> list[KernelIR]:
    """Checked-in library kernels compiled from documented schedules."""
    specs = [
        SpmvSpec(scalar="fp64", schedule="thread_per_row", kernel_name="dsl_spmv_thread"),
        SpmvSpec(
            scalar="fp64",
            schedule="subwarp_per_row",
            lanes_per_row=8,
            kernel_name="dsl_spmv_lpr8",
        ),
        SpmvSpec(
            scalar="fp64",
            schedule="subwarp_per_row",
            lanes_per_row=16,
            kernel_name="dsl_spmv_lpr16",
        ),
        SpmvSpec(scalar="fp64", schedule="warp_per_row", kernel_name="dsl_spmv_warp"),
    ]
    return [spec_to_ir(spec) for spec in specs]

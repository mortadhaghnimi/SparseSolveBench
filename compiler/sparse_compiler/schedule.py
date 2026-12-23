"""CUDA launch schedules for CSR SpMV."""

from __future__ import annotations

from dataclasses import dataclass

from sparse_compiler.errors import CompilerError

SUPPORTED_SCHEDULES = ("thread_per_row", "subwarp_per_row", "warp_per_row")
SUPPORTED_REDUCTIONS = ("sequential", "shuffle_down")
VALID_SUBWARP_LANES = (2, 4, 8, 16)
MIN_BLOCK_SIZE = 32
MAX_BLOCK_SIZE = 1024


@dataclass(frozen=True)
class LaunchSchedule:
    kind: str
    lanes_per_row: int
    reduction: str
    block_size: int

    def __post_init__(self) -> None:
        validate_schedule(self)

    @property
    def rows_per_block(self) -> int:
        return self.block_size // self.lanes_per_row


def validate_schedule(schedule: LaunchSchedule) -> None:
    if schedule.kind not in SUPPORTED_SCHEDULES:
        raise CompilerError(
            f"unsupported schedule '{schedule.kind}'; supported: {', '.join(SUPPORTED_SCHEDULES)}"
        )
    if schedule.reduction not in SUPPORTED_REDUCTIONS:
        raise CompilerError(
            f"unsupported reduction '{schedule.reduction}'; supported: {', '.join(SUPPORTED_REDUCTIONS)}"
        )
    if schedule.block_size < MIN_BLOCK_SIZE or schedule.block_size > MAX_BLOCK_SIZE:
        raise CompilerError(
            f"invalid block size {schedule.block_size}; expected {MIN_BLOCK_SIZE}..{MAX_BLOCK_SIZE}"
        )
    if schedule.block_size % 32 != 0:
        raise CompilerError(
            f"invalid block size {schedule.block_size}; CUDA blocks must be a multiple of 32"
        )

    if schedule.kind == "thread_per_row":
        if schedule.lanes_per_row != 1:
            raise CompilerError("thread_per_row requires lanes_per_row=1")
        if schedule.reduction != "sequential":
            raise CompilerError(
                "incompatible reduction: thread_per_row uses sequential accumulation"
            )
        return

    if schedule.kind == "warp_per_row":
        if schedule.lanes_per_row != 32:
            raise CompilerError("warp_per_row requires lanes_per_row=32")
        if schedule.reduction != "shuffle_down":
            raise CompilerError(
                "incompatible reduction: warp_per_row requires shuffle_down"
            )
        if schedule.block_size % 32 != 0:
            raise CompilerError("warp_per_row block size must be a multiple of 32")
        return

    if schedule.lanes_per_row not in VALID_SUBWARP_LANES:
        raise CompilerError(
            "invalid lane count "
            f"{schedule.lanes_per_row}; subwarp_per_row supports {VALID_SUBWARP_LANES}"
        )
    if schedule.reduction != "shuffle_down":
        raise CompilerError(
            "incompatible reduction: subwarp_per_row requires shuffle_down"
        )
    if 32 % schedule.lanes_per_row != 0:
        raise CompilerError("subwarp lane count must divide the warp size 32")
    if schedule.block_size % schedule.lanes_per_row != 0:
        raise CompilerError("block size must be a multiple of lanes_per_row")


def default_schedule(kind: str, lanes_per_row: int | None = None) -> LaunchSchedule:
    if kind == "thread_per_row":
        return LaunchSchedule(
            kind=kind, lanes_per_row=1, reduction="sequential", block_size=256
        )
    if kind == "warp_per_row":
        return LaunchSchedule(
            kind=kind, lanes_per_row=32, reduction="shuffle_down", block_size=128
        )
    if kind == "subwarp_per_row":
        lanes = 8 if lanes_per_row is None else lanes_per_row
        return LaunchSchedule(
            kind=kind, lanes_per_row=lanes, reduction="shuffle_down", block_size=128
        )
    raise CompilerError(
        f"unsupported schedule '{kind}'; supported: {', '.join(SUPPORTED_SCHEDULES)}"
    )

"""Nsight Compute metric names shared by the query, collection and summary scripts.

Every name here is a full collectable name: a base metric plus the rollup and
submetric suffix that ``ncu --metrics`` expects. ``launch__*`` names are launch
attributes and take no suffix.
"""

from __future__ import annotations

CANDIDATES = (
    "gpu__time_duration.sum",
    "dram__bytes.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors_op_read.sum",
    "l1tex__t_sector_hit_rate.pct",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed.sum",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "launch__registers_per_thread",
    "launch__block_size",
    "launch__grid_size",
    "launch__waves_per_multiprocessor",
)


def base_name(metric: str) -> str:
    """``dram__bytes.sum.per_second`` -> ``dram__bytes``."""
    return metric.split(".", 1)[0]


def is_launch_attribute(metric: str) -> bool:
    return metric.startswith("launch__")

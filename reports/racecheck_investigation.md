# Compute Sanitizer racecheck investigation

This note records only the racecheck excerpts available in the local Clipper
terminal session. The full raw logs remain on Clipper under
`/mnt/home/ghnimim/spmv-sanitizer-logs/`. Those files were not copied into this
repository, so kernel-level counts below are limited to the quoted summaries
and the race lines that were grepped locally.

No hazard is suppressed here. cuSPARSE warnings are reported as recorded and
are not treated as false positives.

## Observed summaries

| Job ID | Raw log | Hazards displayed | Errors | Warnings |
| --- | --- | ---: | ---: | ---: |
| 864656 | `/mnt/home/ghnimim/spmv-sanitizer-logs/864656/racecheck.log` | 14 | 13 | 1 |
| 864657 | `/mnt/home/ghnimim/spmv-sanitizer-logs/864657/racecheck.log` | 3 | 0 | 3 |
| 864658 | `/mnt/home/ghnimim/spmv-sanitizer-logs/864658/racecheck.log` | 3 | 0 | 3 |

The local excerpt does not include `nvidia-smi` output for these three jobs, so
this note does not assign a GPU model to a job ID.

## What the quoted race lines name

Every quoted race line from those three logs names
`cusparse::csrmv_v3_kernel<..., double, ...>` and reports write-write races
inside that vendor kernel. Examples:

- Job 864656 includes `RACECHECKSUMMARY: 14 hazards displayed (13 errors, 1 warning)`.
- Jobs 864657 and 864658 each include `RACECHECKSUMMARY: 3 hazards displayed (0 errors, 3 warnings)`.

The quoted excerpts do not name `spmv_thread_per_row_kernel`,
`spmv_warp_per_row_kernel`, `spmv_short_rows_kernel`, or the generated
`generated_spmv_lpr8` / `generated_spmv_lpr16` kernels. That absence is not
proof that the custom kernels are race-free. The earlier jobs ran the mixed
GPU test suite, so a split racecheck of custom backends versus cuSPARSE is
still required.

The default GPU tests compare every backend against the CPU reference and
currently pass when a CUDA device is present. Correctness agreement does not
clear a racecheck hazard.

## Custom kernels

The custom SpMV kernels write each output element from one owning lane or
thread:

- thread-per-row: one thread writes `y[row]`
- warp-per-row: lane 0 writes `y[row]` after a warp shuffle reduction
- short-row and generated kernels: the lane-0 owner of each row writes `y[row]`

Those kernels do not use shared-memory reductions. That design is not a
substitute for a custom-only racecheck.

## Split racecheck

`sparse_gpu_tests --backends custom` runs only the custom CUDA backends.
`sparse_gpu_tests --backends cusparse` runs only cuSPARSE. The default
invocation still runs the full suite.

Use the Slurm commands in [clipper_validation.md](clipper_validation.md) to
collect separate raw logs for RTX 8000, H100 NVL, and Tesla V100S. Until those
logs exist in this workspace, custom-kernel racecheck results and per-GPU
split counts remain pending.

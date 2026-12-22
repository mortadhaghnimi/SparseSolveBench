# Compute Sanitizer racecheck investigation

This note records the split racecheck results collected on Clipper for jobs
864686 (Quadro RTX 8000), 864687 (H100 NVL), and 864688 (Tesla V100S). The raw
logs remain on Clipper under
`results/spmv/sanitizer/<gpu-label>/20261222T061728Z_<jobid>/`. They were not
copied into this repository.

No hazard is suppressed here. cuSPARSE errors and warnings are reported as
recorded and are not treated as false positives. Failed racecheck runs keep
their original nonzero exit codes.

Compute Sanitizer racecheck is a runtime detector for shared-memory data-access
hazards. NVIDIA documents that the tool currently supports detecting accesses
to on-chip shared memory. A clean racecheck result is therefore evidence about
shared-memory hazards, not a complete proof that every global-memory access is
race-free.

## Recorded split results

| GPU | Job | Backend group | Hazards | Errors | Warnings | Exit code |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Quadro RTX 8000 | 864686 | custom | 0 | 0 | 0 | 0 |
| H100 NVL | 864687 | custom | 0 | 0 | 0 | 0 |
| Tesla V100S | 864688 | custom | 0 | 0 | 0 | 0 |
| Quadro RTX 8000 | 864686 | cuSPARSE | 14 | 13 | 1 | 1 |
| H100 NVL | 864687 | cuSPARSE | 3 | 0 | 3 | 1 |
| Tesla V100S | 864688 | cuSPARSE | 3 | 0 | 3 | 1 |

The summary lines recorded on Clipper used the spaced form:

- `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`
- `RACECHECK SUMMARY: 14 hazards displayed (13 errors, 1 warning)`
- `RACECHECK SUMMARY: 3 hazards displayed (0 errors, 3 warnings)`

Earlier mixed-suite excerpts used the compact form `RACECHECKSUMMARY`. The
summary parser accepts both spellings, and it accepts singular `warning` as
well as plural `warnings`.

## Custom kernels

The custom-backend racecheck runs reported 0 hazards and exit code 0 on all
three GPUs. Those runs executed `sparse_gpu_tests --backends custom`, which
covers thread-per-row, warp-per-row, short-row, adaptive, and generated
kernels, including empty, skewed, long-row, and nondefault-stream cases.

The custom kernels write each output from one owning lane or thread and use
shuffle reductions rather than shared-memory reductions. That design is
consistent with the recorded custom-kernel racecheck results, and it is not a
substitute for those results. The custom-kernel findings are separate from the
cuSPARSE findings below.

## cuSPARSE

The cuSPARSE-only racecheck runs failed on all three GPUs.

On the RTX 8000, the grepped race reports are `Error` or `Warning` lines of
the form `Race reported between Write access` and name
`cusparse::csrmv_v3_kernel<..., double, ...>`. The RTX cuSPARSE numerical
tests still passed: 42 checks, 0 failures. Correctness agreement does not
clear a racecheck hazard.

H100 NVL and Tesla V100S each recorded 3 warnings, 0 errors, and exit code 1.
Those warnings remain open findings. They are not labeled false positives.
This note does not assign a kernel name to the H100 or V100S cuSPARSE
warnings, because the locally quoted greps for those jobs show the summary
counts rather than the race-report lines.

The earlier mixed-suite jobs 864656, 864657, and 864658 also reported
cuSPARSE `csrmv_v3_kernel` races, with compact summaries of 14 hazards
(13 errors, 1 warning) and 3 hazards (0 errors, 3 warnings). Those mixed runs
did not separate custom kernels from cuSPARSE. The split runs now provide
that separation.

## Minimal cuSPARSE reproducer

A smaller follow-up run can isolate the vendor path:

```bash
compute-sanitizer --tool racecheck --error-exitcode 1 \
  ./build/cpp/sparse_gpu_tests --backends cusparse
```

An even smaller matrix-level check is:

```bash
compute-sanitizer --tool racecheck --error-exitcode 1 \
  ./build/cpp/spmv_benchmark --bcsstk14 --precision fp64 --impl cusparse \
  --warmup 0 --repeats 1 --csv /tmp/cusparse_racecheck.csv
```

Keep the raw sanitizer log and the original exit code. Do not add suppressions
unless a later investigation produces evidence that a specific report is not a
shared-memory hazard.

## Parser follow-up

The first RTX summary parse printed `hazards=None` because the log used
`RACECHECK SUMMARY` with singular `1 warning`. That parse failure did not
change the raw log or the recorded exit code 1. Re-running the updated parser
on the preserved Clipper logs is sufficient; the GPU jobs do not need to be
repeated for that parser fix.

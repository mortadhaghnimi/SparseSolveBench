# NVIDIA engineering internship review: Clipper SpMV measurements

This report uses the archived Clipper jobs 864625, 864626, and 864627. Raw CSVs,
sidecars, manifests, environment files, and CPU/GPU test logs are preserved
under `results/spmv/cross_arch/`. Aggregated tables and plots are in
`results/spmv/cross_arch_review/`. No measurement in this report was estimated
or filled in.

The jobs recorded commit `de7bc6bc031fcb927174c31e6e4f60f4b5a0817c`. They did
**not** record a clean source tree. `git_status` in each `environment.txt` is
the line count of `git status --porcelain`, not a boolean:

| Job | GPU | Host | `git_status` porcelain lines | Manifest worktree |
| --- | --- | --- | ---: | --- |
| 864625 | Quadro RTX 8000, cc 7.5 | g005.clipper.gvsu.edu | 6 | dirty |
| 864626 | NVIDIA H100 NVL, cc 9.0 | g051.clipper.gvsu.edu | 4 | dirty |
| 864627 | Tesla V100S-PCIE-32GB, cc 7.0 | g002.clipper.gvsu.edu | 6 | dirty |

The archive does not include the porcelain listing, so the dirty paths are
unknown. These results are therefore measurements from commit `de7bc6b` on a
dirty worktree, not from a verified clean revision.

## Verification

Each job contains 30 case CSVs and 30 sidecars: 3 independent runs times 10
measured cases. Optional public matrices `nos5`, `west0479`, `ash219`,
`bcsstk13`, `gemat11`, and `bcsstk17` were skipped because the Matrix Market
files were missing.

- CPU tests: 141 checks, 0 failures on every job
- GPU tests: 198 checks, 0 failures on every job
- Protocol: `precision=both`, 4 CPU threads, warmup 10, repeats 50, one-shot
  warmup 1, four timing scopes
- CUDA toolkit: 12.9
- Matrix checksums and FP32/FP64 CSR fingerprints match across the three GPUs
- Every recorded CSV row has `correctness_passed=1`

CPU models differ by node, so CPU baselines are reported per job:

| Job | CPU |
| --- | --- |
| 864625 RTX 8000 | Intel Xeon Gold 6230 @ 2.10GHz |
| 864626 H100 NVL | Intel Xeon Gold 6238R @ 2.20GHz |
| 864627 V100S | Intel Xeon Gold 6226 @ 2.70GHz |

`cpu_serial_compute` and `cpu_openmp_compute` are the compute-only baselines.
`cpu_reference` is labeled separately and is not used as a speedup denominator.

Reproduce the review tables from the preserved archive copy:

```bash
python scripts/review_cross_arch_results.py \
  --archive . \
  --output-dir results/spmv/cross_arch_review
```

The review script reads `results/spmv/cross_arch/<gpu>/<stamp>_<jobid>/`.
Adaptive CSV names such as `cuda_adaptive:cuda_short_rows` are treated as
`cuda_adaptive`. The Clipper on-job analysis skipped adaptive regret because it
looked only for the unsuffixed name.

## Tuning and held-out split

Tuning cases, used only for protocol checks and inspection:

- BCSSTK14
- Poisson n=256
- random 1024, seed 20261221

Held-out evaluation cases:

- Poisson n=512
- random 1024 seeds 1, 2, and 3
- random 2048 seed 20261222
- skewed 2048
- long rows 512

Adaptive thresholds were not fitted on these matrices. Held-out rankings below
were not used to retune dispatch.

## Held-out FP64 kernel medians

Each value is the median of the three independent run medians, in milliseconds.
Millisecond tables use seven decimal places so a median that ends in 5 at the
seventh decimal is not rounded away.

| GPU | Case | thread | warp | short | lpr8 | lpr16 | adaptive | cuSPARSE | serial | OpenMP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v100s | longrows_512_s20261221 | 0.0276480 | 0.0051680 | 0.0052000 | 0.0060480 | 0.0051360 | 0.0051360 | 0.0112640 | 0.0290260 | 0.0146725 |
| v100s | poisson512 | 0.0378880 | 0.1064960 | 0.0378880 | 0.0384480 | 0.0614400 | 0.0378880 | 0.0399360 | 1.3292800 | 0.4126690 |
| v100s | random_1024_s1 | 0.0071680 | 0.0051200 | 0.0050560 | 0.0051200 | 0.0051200 | 0.0071680 | 0.0102400 | 0.0079455 | 0.0063300 |
| v100s | random_1024_s2 | 0.0071680 | 0.0051200 | 0.0050400 | 0.0050880 | 0.0051200 | 0.0071680 | 0.0102400 | 0.0077020 | 0.0045245 |
| v100s | random_1024_s3 | 0.0071680 | 0.0051200 | 0.0041440 | 0.0051200 | 0.0051200 | 0.0071680 | 0.0102400 | 0.0081955 | 0.0068535 |
| v100s | random_2048_s20261222 | 0.0102400 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0102400 | 0.0112640 | 0.0319310 | 0.0147540 |
| v100s | skewed_2048_s20261221 | 0.0102400 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0102400 | 0.0112640 | 0.0080735 | 0.0098990 |
| rtx8000 | longrows_512_s20261221 | 0.0368640 | 0.0071840 | 0.0079520 | 0.0071680 | 0.0069600 | 0.0075040 | 0.0162400 | 0.0362855 | 0.0188685 |
| rtx8000 | poisson512 | 0.0508800 | 0.3812160 | 0.0782720 | 0.0778240 | 0.1718880 | 0.0784000 | 0.0632160 | 1.4798400 | 0.4510160 |
| rtx8000 | random_1024_s1 | 0.0082560 | 0.0061120 | 0.0052480 | 0.0050720 | 0.0054560 | 0.0084000 | 0.0122880 | 0.0099565 | 0.0043135 |
| rtx8000 | random_1024_s2 | 0.0081920 | 0.0061120 | 0.0052320 | 0.0051360 | 0.0053920 | 0.0081920 | 0.0122880 | 0.0096320 | 0.0042540 |
| rtx8000 | random_1024_s3 | 0.0082080 | 0.0061280 | 0.0054560 | 0.0051680 | 0.0054400 | 0.0082560 | 0.0122880 | 0.0102925 | 0.0093205 |
| rtx8000 | random_2048_s20261222 | 0.0122880 | 0.0083040 | 0.0067200 | 0.0067360 | 0.0074080 | 0.0126720 | 0.0157280 | 0.0400335 | 0.0135790 |
| rtx8000 | skewed_2048_s20261221 | 0.0120480 | 0.0089760 | 0.0078240 | 0.0071360 | 0.0077280 | 0.0122880 | 0.0162240 | 0.0101205 | 0.0073770 |
| h100 | longrows_512_s20261221 | 0.0257120 | 0.0059520 | 0.0066240 | 0.0067200 | 0.0060800 | 0.0059520 | 0.0118400 | 0.0339155 | 0.0251395 |
| h100 | poisson512 | 0.0090560 | 0.0490560 | 0.0161600 | 0.0165600 | 0.0274400 | 0.0160960 | 0.0201600 | 1.3604700 | 0.4121540 |
| h100 | random_1024_s1 | 0.0082720 | 0.0056960 | 0.0055680 | 0.0056000 | 0.0056960 | 0.0082560 | 0.0121120 | 0.0092805 | 0.0076010 |
| h100 | random_1024_s2 | 0.0081280 | 0.0056640 | 0.0055040 | 0.0055680 | 0.0056640 | 0.0081600 | 0.0118880 | 0.0088600 | 0.0039805 |
| h100 | random_1024_s3 | 0.0084160 | 0.0058880 | 0.0056640 | 0.0057120 | 0.0059840 | 0.0083840 | 0.0122080 | 0.0096465 | 0.0080340 |
| h100 | random_2048_s20261222 | 0.0101120 | 0.0063040 | 0.0064640 | 0.0067040 | 0.0061120 | 0.0100800 | 0.0127040 | 0.0373075 | 0.0122365 |
| h100 | skewed_2048_s20261221 | 0.0113280 | 0.0059360 | 0.0067200 | 0.0067840 | 0.0061120 | 0.0113760 | 0.0127200 | 0.0094405 | 0.0157770 |

On every held-out FP32 and FP64 case, the median-of-three kernel median of the
fastest custom backend was smaller than the cuSPARSE kernel median. The same
statement holds for the tuning cases. Resident-wall medians also favored a
custom backend in every measured case.

cuSPARSE did win three held-out FP64 per-call comparisons:

- V100S Poisson n=512: cuSPARSE 0.3920690 ms versus thread-per-row 0.3951570 ms
- H100 random 2048: cuSPARSE 0.0350620 ms
- H100 skewed 2048: cuSPARSE 0.0349745 ms

Those per-call wins are host-visible repeated-call times, not kernel times.
On the same H100 skewed FP64 case, the serial CPU median is 0.0094405 ms, so
the cuSPARSE per-call win over other GPU paths is still slower than the serial
CPU baseline on that node.

![Held-out FP64 kernel medians](../results/spmv/cross_arch_review/heldout_fp64_kernel_medians.png)

![Held-out FP64 cuSPARSE kernel ratio](../results/spmv/cross_arch_review/heldout_fp64_cusparse_ratio.png)

## Timing scopes and setup cost

Kernel, resident, per-call, and one-shot times are different quantities.
One-shot includes allocation, transfers, and first-touch setup.

| GPU | Case | Impl | kernel | resident | per-call | one-shot |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v100s | poisson512 | cpu_serial_compute | 1.3292800 | 1.3292800 | 1.3292800 | 1.3292800 |
| v100s | poisson512 | cpu_openmp_compute | 0.4126690 | 0.4126690 | 0.4126690 | 0.4126690 |
| v100s | poisson512 | cuda_adaptive | 0.0378880 | 0.0395435 | 0.3958480 | 4.2056500 |
| v100s | poisson512 | cusparse | 0.0399360 | 0.0417510 | 0.3920690 | 4.3377400 |
| rtx8000 | poisson512 | cpu_serial_compute | 1.4798400 | 1.4798400 | 1.4798400 | 1.4798400 |
| rtx8000 | poisson512 | cuda_thread_per_row | 0.0508800 | 0.0526680 | 0.4044430 | 4.2954800 |
| rtx8000 | random_1024_s1 | cpu_openmp_compute | 0.0043135 | 0.0043135 | 0.0043135 | 0.0043135 |
| rtx8000 | random_1024_s1 | cuda_generated_lpr8 | 0.0050720 | 0.0069460 | 0.0188185 | 0.0736820 |
| h100 | poisson512 | cpu_serial_compute | 1.3604700 | 1.3604700 | 1.3604700 | 1.3604700 |
| h100 | poisson512 | cuda_thread_per_row | 0.0090560 | 0.0131160 | 0.3472870 | 4.1808600 |
| h100 | poisson512 | cusparse | 0.0201600 | 0.0240415 | 0.3571170 | 5.5593500 |
| h100 | skewed_2048_s20261221 | cpu_serial_compute | 0.0094405 | 0.0094405 | 0.0094405 | 0.0094405 |
| h100 | skewed_2048_s20261221 | cusparse | 0.0127200 | 0.0165435 | 0.0349745 | 1.4272100 |

On all 63 held-out FP64 run-cases, the fastest GPU kernel one-shot median was
slower than `cpu_serial_compute` on the same job. Per-call GPU medians were
slower than serial CPU on 12/21 V100S, 12/21 RTX 8000, and 14/21 H100 held-out
FP64 run-cases. Small matrices often lose once transfers are included.
cuSPARSE one-shot times are especially large: RTX BCSSTK14 FP64 cuSPARSE
one-shot median is 1.0252700 ms, against 0.2589990 ms for adaptive dispatch.

![Held-out FP64 timing scopes](../results/spmv/cross_arch_review/heldout_fp64_timing_scopes.png)

## Adaptive regret

Adaptive regret is the adaptive kernel median divided by the fastest measured
custom kernel on the same run, matrix, and precision. A value of 1 means
adaptive matched the fastest custom kernel.

| GPU | Case | median regret | min | max | selected mapping | fastest custom |
| --- | --- | ---: | ---: | ---: | --- | --- |
| v100s | longrows_512_s20261221 | 1.003 | 1.000 | 1.200 | cuda_warp_per_row | lpr16, short, warp |
| v100s | poisson512 | 1.000 | 1.000 | 1.000 | cuda_short_rows | short, thread |
| v100s | random_1024_s1 | 1.418 | 1.400 | 1.723 | cuda_thread_per_row | short, warp |
| v100s | random_1024_s2 | 1.422 | 1.400 | 1.723 | cuda_thread_per_row | short, warp |
| v100s | random_1024_s3 | 1.730 | 1.422 | 1.743 | cuda_thread_per_row | short |
| v100s | random_2048_s20261222 | 2.000 | 2.000 | 2.000 | cuda_thread_per_row | short, warp |
| v100s | skewed_2048_s20261221 | 2.000 | 2.000 | 2.000 | cuda_thread_per_row | warp |
| rtx8000 | longrows_512_s20261221 | 1.066 | 1.041 | 1.078 | cuda_warp_per_row | lpr16 |
| rtx8000 | poisson512 | 1.542 | 1.541 | 1.544 | cuda_short_rows | thread |
| rtx8000 | random_1024_s1 | 1.653 | 1.628 | 1.667 | cuda_thread_per_row | lpr8 |
| rtx8000 | random_1024_s2 | 1.595 | 1.554 | 1.636 | cuda_thread_per_row | lpr8, short |
| rtx8000 | random_1024_s3 | 1.598 | 1.598 | 1.606 | cuda_thread_per_row | lpr8 |
| rtx8000 | random_2048_s20261222 | 1.910 | 1.886 | 1.986 | cuda_thread_per_row | lpr8, short |
| rtx8000 | skewed_2048_s20261221 | 1.682 | 1.627 | 1.722 | cuda_thread_per_row | lpr8, short |
| h100 | longrows_512_s20261221 | 1.000 | 0.995 | 1.005 | cuda_warp_per_row | warp |
| h100 | poisson512 | 1.784 | 1.751 | 1.790 | cuda_short_rows | thread |
| h100 | random_1024_s1 | 1.491 | 1.486 | 1.491 | cuda_thread_per_row | lpr8, short |
| h100 | random_1024_s2 | 1.477 | 1.477 | 1.483 | cuda_thread_per_row | short |
| h100 | random_1024_s3 | 1.480 | 1.476 | 1.503 | cuda_thread_per_row | short |
| h100 | random_2048_s20261222 | 1.646 | 1.621 | 1.649 | cuda_thread_per_row | lpr16 |
| h100 | skewed_2048_s20261221 | 1.916 | 1.904 | 1.919 | cuda_thread_per_row | warp |

Adaptive dispatch matched the fastest custom kernel on V100S Poisson n=512 and
was close on the long-row cases. On short irregular held-out matrices it often
selected thread-per-row while a short-row or generated mapping was faster. That
is a measured limitation of the mapping heuristic.

![Held-out FP64 adaptive regret](../results/spmv/cross_arch_review/heldout_fp64_adaptive_regret.png)

## Tuning-set inspection

Held-out evaluation is the ranking set. The tuning cases show the same
qualitative pattern. FP64 kernel winners, median of 3 runs:

| GPU | BCSSTK14 | Poisson n=256 | random 1024 seed 20261221 |
| --- | --- | --- | --- |
| V100S | generated lpr16, 0.0061280 ms | thread-per-row, 0.0081920 ms | short-rows, 0.0049920 ms |
| RTX 8000 | short-rows, 0.0070880 ms | thread-per-row, 0.0114720 ms | generated lpr8, 0.0052160 ms |
| H100 NVL | generated lpr16, 0.0056320 ms | thread-per-row, 0.0066400 ms | short-rows, 0.0056480 ms |

These tuning timings were not used to change the frozen dispatch rule.

## Variability

Most held-out FP64 kernel medians were stable across the three runs. One
exception is V100S long-row `cuda_short_rows`: run medians were 0.005200 ms,
0.005120 ms, and 0.009168 ms. The reported aggregate uses the median of those
three run medians and does not drop the slow run.

H100 OpenMP long-row times also varied: the three run medians spanned
0.0117455 ms to 0.0300765 ms. CPU comparisons stay within one job and one CPU
model.

## Historical results and racecheck

The commit `207ca26` RTX 8000 tables remain historical results for that
revision and methodology. They are not mixed with these `de7bc6b` timings.

Racecheck findings are unchanged: custom-kernel racecheck reported 0 hazards
on RTX 8000, H100 NVL, and V100S; cuSPARSE racecheck failed on all three GPUs.
See [racecheck_investigation.md](racecheck_investigation.md).

## Limitations

- The measured worktree was dirty; dirty paths were not archived.
- Optional public matrices were not measured.
- A100 / SM80 was not measured.
- Nsight reports were not collected.
- Three independent runs are enough to show large ranking gaps and not enough
  to treat small median differences as decisive.
- Cross-GPU rankings mix different nodes, drivers, and CPU models. H100 and
  RTX 8000 jobs reported CUDA driver version 13030; the V100S job reported
  12090.
- Kernel speedups over CPU mix CUDA-event time with host CPU time.

Full per-scope aggregates, including FP32, are in
[timing_summary.csv](../results/spmv/cross_arch_review/timing_summary.csv).
Per-run adaptive regret is in
[adaptive_regret.csv](../results/spmv/cross_arch_review/adaptive_regret.csv).
Per-run backend comparisons are in
[backend_comparison.csv](../results/spmv/cross_arch_review/backend_comparison.csv).

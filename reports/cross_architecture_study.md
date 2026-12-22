# NVIDIA engineering internship review: Clipper SpMV measurements

This report uses the clean-source Clipper jobs 864716, 864717, and 864718 from
commit `e2d99332b820333ff0d6cb177d65cd0c2eef1dd5`. Raw CSVs, sidecars,
manifests, environment files, and CPU/GPU test logs are preserved under
`results/spmv/cross_arch_clean_e2d9933/`. Aggregated tables and plots are in
`results/spmv/cross_arch_clean_review/`. No measurement in this report was
estimated or filled in.

The earlier jobs 864625, 864626, and 864627 remain unchanged under
`results/spmv/cross_arch/`. Those jobs recorded commit `de7bc6b` on a dirty worktree,
with nonzero `git_status` counts, and are not relabeled as clean-source
measurements. Historical commit `207ca26` RTX 8000 tables remain a separate
revision and methodology.

## Clean-source provenance

Jobs 864716, 864717, and 864718 recorded a clean source tree. `git_status` in
each `environment.txt` is the line count of `git status --porcelain`. Every
manifest and sidecar reports `git_worktree=clean` and commit
`e2d99332b820333ff0d6cb177d65cd0c2eef1dd5`. Builds, results, and Slurm stdout
were written outside the Git worktree.

| Job | GPU | Host | `git_status` porcelain lines | Manifest worktree |
| --- | --- | --- | ---: | --- |
| 864716 | Quadro RTX 8000, cc 7.5 | g005.clipper.gvsu.edu | 0 | clean |
| 864717 | NVIDIA H100 NVL, cc 9.0 | g051.clipper.gvsu.edu | 0 | clean |
| 864718 | Tesla V100S-PCIE-32GB, cc 7.0 | g002.clipper.gvsu.edu | 0 | clean |

The earlier dirty-worktree jobs remain:

| Job | GPU | Host | `git_status` porcelain lines | Manifest worktree |
| --- | --- | --- | ---: | --- |
| 864625 | Quadro RTX 8000, cc 7.5 | g005.clipper.gvsu.edu | 6 | dirty |
| 864626 | NVIDIA H100 NVL, cc 9.0 | g051.clipper.gvsu.edu | 4 | dirty |
| 864627 | Tesla V100S-PCIE-32GB, cc 7.0 | g002.clipper.gvsu.edu | 6 | dirty |

Those dirty jobs did not archive the porcelain listing, so their dirty paths
are unknown.

## Verification

Each clean job contains 30 case CSVs and 30 sidecars: 3 independent runs times
10 measured cases. Across the three GPUs that is 90 benchmark CSVs. Optional
public matrices `nos5`, `west0479`, `ash219`, `bcsstk13`, `gemat11`, and
`bcsstk17` were skipped because the Matrix Market files were missing.

- CPU tests: 141 checks, 0 failures on every job
- GPU tests: 198 checks, 0 failures on every job
- Protocol: `precision=both`, 4 CPU threads, warmup 10, repeats 50, one-shot
  warmup 1, four timing scopes
- CUDA toolkit: 12.9
- Matrix checksums and FP32/FP64 CSR fingerprints match across the three clean
  GPUs and also match the earlier dirty-worktree jobs
- Every recorded CSV row has `correctness_passed=1`

CPU models differ by node, so CPU baselines are reported per job:

| Job | CPU |
| --- | --- |
| 864716 RTX 8000 | Intel Xeon Gold 6230 @ 2.10GHz |
| 864717 H100 NVL | Intel Xeon Gold 6238R @ 2.20GHz |
| 864718 V100S | Intel Xeon Gold 6226 @ 2.70GHz |

`cpu_serial_compute` and `cpu_openmp_compute` are the compute-only baselines.
`cpu_reference` is labeled separately and is not used as a speedup denominator.

Reproduce the clean review tables from the preserved import:

```bash
python scripts/review_cross_arch_results.py \
  --archive results/spmv/cross_arch_clean_e2d9933 \
  --output-dir results/spmv/cross_arch_clean_review \
  --campaign clean \
  --compare-with results/spmv/cross_arch \
  --compare-campaign dirty
```

The review script reads `results/spmv/cross_arch_clean_e2d9933/<gpu>/`.
Adaptive CSV names such as `cuda_adaptive:cuda_short_rows` are treated as
`cuda_adaptive`.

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

## Timing scopes and CPU baselines

The four recorded scopes are different quantities:

- `kernel_event`: CUDA-event time around resident SpMV
- `resident_wall`: host clock around repeated resident SpMV plus synchronization
- `per_call_wall`: H2D(`x`) + SpMV + D2H(`y`), with the matrix resident
- `oneshot_wall`: cold allocation, upload, optional cuSPARSE setup, and the product

CPU rows reuse the same recorded median in every scope because those paths are
host-only. GPU-versus-CPU comparisons in this report use `cpu_serial_compute`
or `cpu_openmp_compute` from the same job. They do not mix a kernel time with a
one-shot time, and they do not use `cpu_reference` as the denominator.

## Held-out FP64 kernel medians

Each value is the median of the three independent run medians, in milliseconds.
Millisecond tables use seven decimal places so a median that ends in 5 at the
seventh decimal is not rounded away. These are `kernel_event` medians.

| GPU | Case | thread | warp | short | lpr8 | lpr16 | adaptive | cuSPARSE | serial | OpenMP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v100s | longrows_512_s20261221 | 0.0286720 | 0.0061440 | 0.0061440 | 0.0061440 | 0.0061440 | 0.0061440 | 0.0122880 | 0.0290420 | 0.0154145 |
| v100s | poisson512 | 0.0378880 | 0.1064960 | 0.0378880 | 0.0379520 | 0.0614400 | 0.0378880 | 0.0399200 | 1.3211400 | 0.4084930 |
| v100s | random_1024_s1 | 0.0071680 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0071680 | 0.0102400 | 0.0079780 | 0.0062880 |
| v100s | random_1024_s2 | 0.0081920 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0051200 | 0.0081920 | 0.0112640 | 0.0076900 | 0.0061620 |
| v100s | random_1024_s3 | 0.0071680 | 0.0051200 | 0.0051040 | 0.0051040 | 0.0051200 | 0.0071680 | 0.0102400 | 0.0081920 | 0.0069190 |
| v100s | random_2048_s20261222 | 0.0102400 | 0.0061440 | 0.0061440 | 0.0061440 | 0.0060960 | 0.0102400 | 0.0122880 | 0.0319820 | 0.0144240 |
| v100s | skewed_2048_s20261221 | 0.0102400 | 0.0061440 | 0.0061440 | 0.0061440 | 0.0051200 | 0.0102400 | 0.0117120 | 0.0080955 | 0.0096880 |
| rtx8000 | longrows_512_s20261221 | 0.0368640 | 0.0070400 | 0.0078080 | 0.0070720 | 0.0068320 | 0.0072800 | 0.0157920 | 0.0363130 | 0.0139280 |
| rtx8000 | poisson512 | 0.0509440 | 0.3810880 | 0.0783520 | 0.0778240 | 0.1718080 | 0.0782400 | 0.0630080 | 1.4919300 | 0.4510320 |
| rtx8000 | random_1024_s1 | 0.0083520 | 0.0061120 | 0.0053760 | 0.0053120 | 0.0053760 | 0.0083840 | 0.0123200 | 0.0100140 | 0.0038930 |
| rtx8000 | random_1024_s2 | 0.0082080 | 0.0061440 | 0.0053440 | 0.0052480 | 0.0055360 | 0.0081920 | 0.0123520 | 0.0095430 | 0.0039000 |
| rtx8000 | random_1024_s3 | 0.0082560 | 0.0061440 | 0.0055200 | 0.0052640 | 0.0055520 | 0.0082720 | 0.0123840 | 0.0102220 | 0.0095890 |
| rtx8000 | random_2048_s20261222 | 0.0122880 | 0.0082240 | 0.0067520 | 0.0066560 | 0.0073280 | 0.0131040 | 0.0159680 | 0.0399610 | 0.0134120 |
| rtx8000 | skewed_2048_s20261221 | 0.0122880 | 0.0097600 | 0.0079200 | 0.0070720 | 0.0078080 | 0.0122880 | 0.0160320 | 0.0101380 | 0.0078615 |
| h100 | longrows_512_s20261221 | 0.0257600 | 0.0059520 | 0.0066560 | 0.0066560 | 0.0060800 | 0.0060000 | 0.0121600 | 0.0338740 | 0.0183180 |
| h100 | poisson512 | 0.0092160 | 0.0491200 | 0.0162560 | 0.0166720 | 0.0275520 | 0.0162880 | 0.0206400 | 1.3567400 | 0.4109880 |
| h100 | random_1024_s1 | 0.0083360 | 0.0058240 | 0.0055680 | 0.0056640 | 0.0058240 | 0.0084160 | 0.0122880 | 0.0093305 | 0.0080595 |
| h100 | random_1024_s2 | 0.0082240 | 0.0057600 | 0.0055360 | 0.0056960 | 0.0057920 | 0.0082880 | 0.0122560 | 0.0089805 | 0.0072260 |
| h100 | random_1024_s3 | 0.0082560 | 0.0057920 | 0.0055680 | 0.0056160 | 0.0058880 | 0.0082560 | 0.0118720 | 0.0096825 | 0.0085505 |
| h100 | random_2048_s20261222 | 0.0100000 | 0.0062080 | 0.0064320 | 0.0066080 | 0.0061120 | 0.0099520 | 0.0123680 | 0.0372810 | 0.0122725 |
| h100 | skewed_2048_s20261221 | 0.0114400 | 0.0060480 | 0.0067840 | 0.0068160 | 0.0061760 | 0.0114400 | 0.0127840 | 0.0094310 | 0.0157170 |

On every held-out FP32 and FP64 case, the median-of-three `kernel_event` median
of the fastest custom backend was smaller than the cuSPARSE kernel median. The
same statement holds for the tuning cases. Resident-wall medians also favored a
custom backend in every measured case.

cuSPARSE won two held-out FP64 per-call comparisons:

- H100 random 2048: cuSPARSE 0.0348895 ms versus thread-per-row 0.0379045 ms
- H100 skewed 2048: cuSPARSE 0.0350635 ms versus adaptive 0.0379920 ms

Those per-call wins are host-visible repeated-call times, not kernel times.
On the same H100 skewed FP64 case, the serial CPU median is 0.0094310 ms, so
the cuSPARSE per-call win over other GPU paths is still slower than the serial
CPU baseline on that node. The earlier dirty-worktree V100S Poisson n=512
per-call cuSPARSE win did not repeat: clean thread-per-row per-call median is
0.3909260 ms versus cuSPARSE 0.3945880 ms.

![Held-out FP64 kernel medians](../results/spmv/cross_arch_clean_review/heldout_fp64_kernel_medians.png)

![Held-out FP64 cuSPARSE kernel ratio](../results/spmv/cross_arch_clean_review/heldout_fp64_cusparse_ratio.png)

## Timing scopes and setup cost

Kernel, resident, per-call, and one-shot times are different quantities.
One-shot includes allocation, transfers, and first-touch setup.

| GPU | Case | Impl | kernel | resident | per-call | one-shot |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v100s | poisson512 | cpu_serial_compute | 1.3211400 | 1.3211400 | 1.3211400 | 1.3211400 |
| v100s | poisson512 | cpu_openmp_compute | 0.4084930 | 0.4084930 | 0.4084930 | 0.4084930 |
| v100s | poisson512 | cuda_adaptive | 0.0378880 | 0.0393645 | 0.3986410 | 4.2049500 |
| v100s | poisson512 | cusparse | 0.0399200 | 0.0418300 | 0.3945880 | 4.3248100 |
| rtx8000 | poisson512 | cpu_serial_compute | 1.4919300 | 1.4919300 | 1.4919300 | 1.4919300 |
| rtx8000 | poisson512 | cuda_thread_per_row | 0.0509440 | 0.0526665 | 0.4028680 | 4.2934000 |
| rtx8000 | random_1024_s1 | cpu_openmp_compute | 0.0038930 | 0.0038930 | 0.0038930 | 0.0038930 |
| rtx8000 | random_1024_s1 | cuda_generated_lpr8 | 0.0053120 | 0.0071425 | 0.0189465 | 0.0747655 |
| h100 | poisson512 | cpu_serial_compute | 1.3567400 | 1.3567400 | 1.3567400 | 1.3567400 |
| h100 | poisson512 | cuda_thread_per_row | 0.0092160 | 0.0132590 | 0.3503670 | 4.1904000 |
| h100 | poisson512 | cusparse | 0.0206400 | 0.0244245 | 0.3571390 | 5.5738600 |
| h100 | skewed_2048_s20261221 | cpu_serial_compute | 0.0094310 | 0.0094310 | 0.0094310 | 0.0094310 |
| h100 | skewed_2048_s20261221 | cusparse | 0.0127840 | 0.0165930 | 0.0350635 | 1.4297700 |

On all 63 held-out FP64 run-cases, the fastest GPU kernel one-shot median was
slower than `cpu_serial_compute` on the same job. Per-call GPU medians of the
fastest kernel were slower than serial CPU on 12/21 V100S, 12/21 RTX 8000, and
13/21 H100 held-out FP64 run-cases. Small matrices often lose once transfers
are included. cuSPARSE one-shot times are especially large: RTX BCSSTK14 FP64
cuSPARSE one-shot median is 1.0209100 ms, against 0.2612240 ms for adaptive
dispatch.

![Held-out FP64 timing scopes](../results/spmv/cross_arch_clean_review/heldout_fp64_timing_scopes.png)

## Adaptive regret

Adaptive regret is the adaptive kernel median divided by the fastest measured
custom kernel on the same run, matrix, and precision. A value of 1 means
adaptive matched the fastest custom kernel.

| GPU | Case | median regret | min | max | selected mapping | fastest custom |
| --- | --- | ---: | ---: | ---: | --- | --- |
| v100s | longrows_512_s20261221 | 1.000 | 1.000 | 1.000 | cuda_warp_per_row | short, warp |
| v100s | poisson512 | 1.000 | 1.000 | 1.000 | cuda_short_rows | short, thread |
| v100s | random_1024_s1 | 1.400 | 1.400 | 1.409 | cuda_thread_per_row | short, warp |
| v100s | random_1024_s2 | 1.600 | 1.597 | 1.600 | cuda_thread_per_row | warp |
| v100s | random_1024_s3 | 1.427 | 1.409 | 1.600 | cuda_thread_per_row | lpr8, short, warp |
| v100s | random_2048_s20261222 | 1.680 | 1.667 | 2.000 | cuda_thread_per_row | lpr16, warp |
| v100s | skewed_2048_s20261221 | 2.000 | 1.988 | 2.000 | cuda_thread_per_row | lpr16 |
| rtx8000 | longrows_512_s20261221 | 1.047 | 1.041 | 1.066 | cuda_warp_per_row | lpr8, lpr16 |
| rtx8000 | poisson512 | 1.537 | 1.534 | 1.539 | cuda_short_rows | thread |
| rtx8000 | random_1024_s1 | 1.578 | 1.556 | 1.627 | cuda_thread_per_row | lpr8, short |
| rtx8000 | random_1024_s2 | 1.561 | 1.552 | 1.591 | cuda_thread_per_row | lpr8 |
| rtx8000 | random_1024_s3 | 1.571 | 1.538 | 1.585 | cuda_thread_per_row | lpr8 |
| rtx8000 | random_2048_s20261222 | 1.949 | 1.927 | 1.969 | cuda_thread_per_row | lpr8 |
| rtx8000 | skewed_2048_s20261221 | 1.670 | 1.658 | 1.738 | cuda_thread_per_row | lpr8 |
| h100 | longrows_512_s20261221 | 1.000 | 0.995 | 1.008 | cuda_warp_per_row | warp |
| h100 | poisson512 | 1.773 | 1.767 | 1.778 | cuda_short_rows | thread |
| h100 | random_1024_s1 | 1.499 | 1.494 | 1.511 | cuda_thread_per_row | short |
| h100 | random_1024_s2 | 1.488 | 1.487 | 1.497 | cuda_thread_per_row | short |
| h100 | random_1024_s3 | 1.483 | 1.476 | 1.490 | cuda_thread_per_row | short |
| h100 | random_2048_s20261222 | 1.637 | 1.619 | 1.644 | cuda_thread_per_row | lpr16 |
| h100 | skewed_2048_s20261221 | 1.892 | 1.880 | 1.914 | cuda_thread_per_row | warp |

Adaptive dispatch matched the fastest custom kernel on V100S Poisson n=512 and
V100S long rows, and was close on H100 long rows. On short irregular held-out
matrices it often selected thread-per-row while a short-row or generated
mapping was faster. Held-out FP64 regret reached 2.0. That is a measured
limitation of the mapping heuristic.

![Held-out FP64 adaptive regret](../results/spmv/cross_arch_clean_review/heldout_fp64_adaptive_regret.png)

## Tuning-set inspection

Held-out evaluation is the ranking set. The tuning cases show the same
qualitative custom-versus-cuSPARSE pattern. FP64 kernel winners, median of 3
runs:

| GPU | BCSSTK14 | Poisson n=256 | random 1024 seed 20261221 |
| --- | --- | --- | --- |
| V100S | generated lpr16, 0.0061120 ms | thread-per-row, 0.0081920 ms | warp-per-row, 0.0051200 ms |
| RTX 8000 | short-rows, 0.0068000 ms | thread-per-row, 0.0107520 ms | generated lpr8, 0.0052640 ms |
| H100 NVL | generated lpr16, 0.0057120 ms | thread-per-row, 0.0066880 ms | short-rows, 0.0056960 ms |

These tuning timings were not used to change the frozen dispatch rule.

## Variability within the clean runs

Most held-out FP64 kernel medians were stable across the three clean runs.
The median run range for held-out FP64 GPU kernel medians was 0.0001440 ms.
V100S short-row, warp, and generated mappings often moved by one CUDA-event
tick of 0.0010240 ms. V100S long-row `cuda_short_rows` run medians were
0.0051200 ms, 0.0061440 ms, and 0.0061440 ms. The reported aggregate uses the
median of those three run medians and does not drop a run.

H100 OpenMP long-row times also varied: the three run medians were
0.0114715 ms, 0.0183180 ms, and 0.0231350 ms. CPU comparisons stay within one
job and one CPU model. RTX 8000 OpenMP random 1024 seed 1 run medians were
0.0038635 ms, 0.0038930 ms, and 0.0039060 ms.

## Clean versus dirty comparison

The clean and dirty campaigns used the same matrices, fingerprints, and timing
protocol, but different commits: clean `e2d9933` and dirty `de7bc6b`. They are
compared here as two recorded campaigns, not as a controlled measurement of
dirty-worktree overhead alone.

For the 210 held-out FP64 `kernel_event` median pairs, including CPU rows:

- median absolute relative change: 0.0077747
- 182/210 pairs changed by at most 5 percent
- 192/210 pairs changed by at most 10 percent
- largest absolute relative change: H100 random 1024 seed 2 OpenMP, clean
  0.0072260 ms versus dirty 0.0039805 ms

GPU kernel medians were more stable on RTX 8000 and H100 than on V100S. All 49
H100 held-out FP64 GPU kernel pairs changed by at most 5 percent. All 49 RTX
8000 pairs changed by at most 10 percent. Several V100S short kernels moved
from 0.0051200 ms to 0.0061440 ms, a one-tick CUDA-event change that is large
in relative terms.

The fastest custom kernel ranking matched on 15/21 held-out FP64 cases. The
six changes were:

- V100S random 1024 seed 1: dirty short-rows, clean warp-per-row
- V100S random 1024 seed 2: dirty short-rows, clean warp-per-row
- V100S random 2048: dirty warp-per-row, clean generated lpr16
- V100S skewed 2048: dirty warp-per-row, clean generated lpr16
- V100S long rows: dirty generated lpr16, clean warp-per-row
- RTX 8000 random 2048: dirty short-rows, clean generated lpr8

The qualitative custom-versus-cuSPARSE kernel ranking did not change: a custom
backend still had the smaller held-out FP64 kernel median on every case.
One-shot GPU times remained slower than same-job serial CPU on all 63 held-out
FP64 run-cases in both campaigns.

Full clean-versus-dirty medians and run ranges are in
[clean_vs_dirty.csv](../results/spmv/cross_arch_clean_review/clean_vs_dirty.csv).

## Historical results and racecheck

The commit `207ca26` RTX 8000 tables remain historical results for that
revision and methodology. They are not mixed with these `e2d9933` timings.
The dirty-worktree `de7bc6b` jobs remain archived separately and are not
treated as clean-source measurements.

Racecheck findings are separate from these SpMV timings and are unchanged:
custom-kernel racecheck reported 0 hazards on RTX 8000, H100 NVL, and V100S;
cuSPARSE racecheck failed on all three GPUs. The RTX 8000 cuSPARSE run
reported 14 hazards, 13 errors, 1 warning, and exit code 1. H100 NVL and
Tesla V100S each reported 3 warnings and exit code 1. Those findings are not
labeled false positives. See
[racecheck_investigation.md](racecheck_investigation.md).

## Limitations

- Optional public matrices were not measured.
- A100 / SM80 was not measured.
- Nsight reports were not collected.
- Three independent runs are enough to show large ranking gaps and not enough
  to treat small median differences as decisive, especially on V100S kernels
  near one CUDA-event tick.
- Cross-GPU rankings mix different nodes, drivers, and CPU models. H100 and
  RTX 8000 jobs reported CUDA driver version 13030; the V100S job reported
  12090.
- Kernel times and CPU times use different clocks.
- Clean-versus-dirty differences mix a commit change with ordinary run-to-run
  variation.

Full per-scope aggregates, including FP32, are in
[timing_summary.csv](../results/spmv/cross_arch_clean_review/timing_summary.csv).
Per-run adaptive regret is in
[adaptive_regret.csv](../results/spmv/cross_arch_clean_review/adaptive_regret.csv).
Per-run backend comparisons are in
[backend_comparison.csv](../results/spmv/cross_arch_clean_review/backend_comparison.csv).

# SpMV Performance Analysis Notes

This document separates hypotheses from measurements. SpMV kernels have not been
profiled with Nsight Compute, so the SpMV statements below are not backed by
hardware counters. Counters for the SpMM kernels are in [spmm.md](spmm.md).

## Hypotheses

These statements are expected behavior, not measured bottlenecks.

1. CSR SpMV is usually memory-sensitive because each nonzero contributes a small
   amount of arithmetic and still requires index and value traffic.
2. Thread-per-row is simple and can work well when rows are short and similar in
   length. Divergence grows when neighboring rows have very different lengths.
3. Warp-per-row can keep a warp busy on a long row and can coalesce CSR reads.
   On a short row, many lanes do no arithmetic.
4. A mapping with several short rows per warp is intended to reduce idle lanes
   when every row is short.
5. Irregular column indices make the gathers from \(x\) less regular. Cache
   reuse of \(x\) depends on the pattern.
6. Host transfers and setup can dominate a single SpMV even when the kernel is
   fast.
7. Historical kernel rankings on two matrices do not imply a winner on every
   matrix.

## Measured findings from commit `207ca26`

The following findings come only from
[results/spmv/rtx8000_207ca26/bcsstk14.csv](../results/spmv/rtx8000_207ca26/bcsstk14.csv)
and
[results/spmv/rtx8000_207ca26/poisson256.csv](../results/spmv/rtx8000_207ca26/poisson256.csv).
They were collected on a Quadro RTX 8000 with CUDA 12.9. The CPU denominator in
those files is the serial correctness reference, not the later compute-only
baseline.

- On BCSSTK14 FP64, warp-per-row had the smallest recorded kernel median,
  0.009824 ms. Thread-per-row was 0.0188 ms and cuSPARSE was 0.016432 ms.
- On Poisson n=256 FP64, thread-per-row had the smallest recorded kernel median,
  0.01112 ms. Warp-per-row was 0.124928 ms and cuSPARSE was 0.025408 ms.
- Host-visible Poisson FP64 thread-per-row per-call latency was 0.11374 ms.
  One-shot latency was 2.04002 ms, which is larger than the serial CPU
  reference median of 0.719818 ms.

Those rankings are specific to those inputs, that GPU, and that timing method.

## Historical tables from commit `207ca26`

The tables below use the median times in
[results/spmv/rtx8000_207ca26/bcsstk14.csv](../results/spmv/rtx8000_207ca26/bcsstk14.csv)
and
[results/spmv/rtx8000_207ca26/poisson256.csv](../results/spmv/rtx8000_207ca26/poisson256.csv).
They belong to commit `207ca26`. Kernel, resident, and per-call timings used
10 warm-up iterations and 50 repeats. One-shot timing used 1 warm-up and 50
repeats. The CPU column is the serial reference on an Intel Xeon Gold 6230.
The GPU is a Quadro RTX 8000.

Kernel speedup is the serial CPU reference median divided by the GPU
`kernel_event` median. That ratio mixes a host CPU clock with CUDA-event
kernel time.

| Matrix | Precision | Implementation | Kernel median (ms) | Kernel speedup vs CPU reference |
| --- | --- | --- | ---: | ---: |
| BCSSTK14 | FP32 | CPU | 0.124862 | 1.00× |
| BCSSTK14 | FP32 | thread-per-row | 0.016064 | 7.77× |
| BCSSTK14 | FP32 | warp-per-row | 0.00624 | 20.01× |
| BCSSTK14 | FP32 | cuSPARSE | 0.014336 | 8.71× |
| BCSSTK14 | FP64 | CPU | 0.123698 | 1.00× |
| BCSSTK14 | FP64 | thread-per-row | 0.0188 | 6.58× |
| BCSSTK14 | FP64 | warp-per-row | 0.009824 | 12.59× |
| BCSSTK14 | FP64 | cuSPARSE | 0.016432 | 7.53× |
| Poisson n=256 | FP32 | CPU | 0.65247 | 1.00× |
| Poisson n=256 | FP32 | thread-per-row | 0.008704 | 74.96× |
| Poisson n=256 | FP32 | warp-per-row | 0.044208 | 14.76× |
| Poisson n=256 | FP32 | cuSPARSE | 0.01848 | 35.31× |
| Poisson n=256 | FP64 | CPU | 0.719818 | 1.00× |
| Poisson n=256 | FP64 | thread-per-row | 0.01112 | 64.73× |
| Poisson n=256 | FP64 | warp-per-row | 0.124928 | 5.76× |
| Poisson n=256 | FP64 | cuSPARSE | 0.025408 | 28.33× |

| Matrix | Precision | Implementation | Resident (ms) | Per-call (ms) | One-shot (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| BCSSTK14 | FP64 | CPU reference | 0.123698 | 0.123698 | 0.123698 |
| BCSSTK14 | FP64 | thread-per-row | 0.0213105 | 0.0377355 | 1.00835 |
| BCSSTK14 | FP64 | warp-per-row | 0.0115695 | 0.0301235 | 1.0377 |
| BCSSTK14 | FP64 | cuSPARSE | 0.0185505 | 0.034694 | 1.00525 |
| Poisson n=256 | FP64 | CPU reference | 0.719818 | 0.719818 | 0.719818 |
| Poisson n=256 | FP64 | thread-per-row | 0.013114 | 0.11374 | 2.04002 |
| Poisson n=256 | FP64 | warp-per-row | 0.126882 | 0.228663 | 2.15472 |
| Poisson n=256 | FP64 | cuSPARSE | 0.027771 | 0.130754 | 2.0729 |

Clipper validation of commit `207ca26` reported 89 CPU checks, 60 GPU checks,
and Compute Sanitizer memcheck with 0 errors. CUDA 12.9 is recorded from that
validation report.

Earlier RTX 8000 files remain in
[bcsstk14_timed_v2.csv](../results/spmv/bcsstk14_timed_v2.csv) and
[poisson256_timed_v2.csv](../results/spmv/poisson256_timed_v2.csv).

## Structural context for later measurements

[data/matrices/characterization.json](../data/matrices/characterization.json)
records row-length statistics. They are useful for forming hypotheses:

- Poisson rows are short, so a full warp per row can waste lanes.
- BCSSTK14 has a mean of about 35 nonzeros per row and a maximum of 48.
- ash219 is rectangular and every row has length 2.
- west0479 and gemat11 have short, irregular rows.
- bcsstk13 and bcsstk17 have longer and more variable rows.

Clean-source Clipper jobs 864716, 864717, and 864718 recorded timings for the
new kernels and the frozen suite on Tesla V100S, Quadro RTX 8000, and H100
NVL from commit `e2d9933`. Earlier jobs 864625, 864626, and 864627 used commit
`de7bc6b` on a dirty worktree and remain archived separately. Held-out
evaluation, adaptive regret, timing scopes, and the cases where setup
dominates are in
[cross_architecture_study.md](cross_architecture_study.md). Optional public
matrices were not measured in those jobs. Larger SuiteSparse matrices were
measured later; see [suitesparse_study.md](suitesparse_study.md). A100 remains
unmeasured.

## What a later profiler run should inspect

If Nsight Compute is available, query the installed metric names first:

```bash
bash scripts/profile_nsight.sh --mode metrics --output-dir "$SCRATCH/nsight_metrics"
```

Candidate quantities, if the installed version supports them, include kernel
duration, DRAM traffic, memory throughput, active warps, occupancy, and stall
reasons. Metric names differ across GPUs and Nsight versions. Do not assume a
name is valid until `--query-metrics` lists it.

Nsight Systems can show kernel launches, host API overhead, copies, and
synchronization. No Nsight Systems trace was collected.

## Timing-scope change

Commit `207ca26` created a cuSPARSE handle even for custom kernels in some
one-shot paths, and `cusparseSetStream` was previously inside the timed
multiply path. The current code creates a cuSPARSE handle only for the cuSPARSE
backend with `nnz > 0`, and `multiply_prepared` no longer calls
`cusparseSetStream`. New kernel timings are therefore not automatically
comparable to the historical CSVs without stating that methodology change.
The historical files themselves are unchanged.

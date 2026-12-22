# SpMV Performance Analysis Notes

This document separates hypotheses from measurements. No Nsight report has been
collected in the current working tree. Profiling on this Windows machine is
pending because the CUDA toolkit and Nsight tools are not available here.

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
matrices were not measured. A100 remains unmeasured.

## What a later profiler run should inspect

If Nsight Compute is available, query the installed metric names first:

```bash
bash scripts/profile_nsight.sh --mode metrics --output-dir results/spmv/nsight_metrics_check --poisson 32
```

Candidate quantities, if the installed version supports them, include kernel
duration, DRAM traffic, memory throughput, active warps, occupancy, and stall
reasons. Metric names differ across GPUs and Nsight versions. Do not assume a
name is valid until `--query-metrics` lists it.

Nsight Systems can show kernel launches, host API overhead, copies, and
synchronization. That workflow is optional and also pending.

## Timing-scope change

Commit `207ca26` created a cuSPARSE handle even for custom kernels in some
one-shot paths, and `cusparseSetStream` was previously inside the timed
multiply path. The current code creates a cuSPARSE handle only for the cuSPARSE
backend with `nnz > 0`, and `multiply_prepared` no longer calls
`cusparseSetStream`. New kernel timings are therefore not automatically
comparable to the historical CSVs without stating that methodology change.
The historical files themselves are unchanged.

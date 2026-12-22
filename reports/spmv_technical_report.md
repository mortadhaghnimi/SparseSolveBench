# CSR SpMV Technical Report

This note describes the C++/CUDA sparse matrix-vector product in SparseSolveBench.
It is written for a scientific-computing reader. It does not claim a complete GPU
iterative solver.

## 1. Problem and CSR

The computational kernel is

\[
y = Ax,
\]

where \(A \in \mathbb{R}^{m \times n}\) is sparse. Compressed Sparse Row (CSR)
stores three arrays:

- `values[nnz]`: nonzero values
- `col_indices[nnz]`: column index of each nonzero
- `row_offsets[m+1]`: start of each row, with `row_offsets[m] = nnz`

Row \(i\) occupies the half-open interval
`[row_offsets[i], row_offsets[i+1])`. Empty rows produce \(y_i = 0\).
Rectangular matrices are allowed.

COO stores triples `(row, column, value)`. CSR is usually cheaper for repeated
SpMV because the row pointer makes each row a contiguous segment. COO is
convenient for assembly and Matrix Market input. This project converts Matrix
Market COO to CSR and can sum duplicate entries.

## 2. Complexity and arithmetic intensity

A CSR SpMV performs one multiply and one add per stored nonzero, so the
arithmetic work is \(2\,\mathrm{nnz}\) flops if fused multiply-add is counted as
two flops. The memory traffic is at least the CSR arrays plus the vectors.
A simple model that reads each CSR entry once, reads \(x\) once, and writes
\(y\) once is

\[
(m+1)\cdot 4 + \mathrm{nnz}\cdot 4 + \mathrm{nnz}\cdot s + n\cdot s + m\cdot s
\]

bytes, where \(s=4\) for FP32 and \(s=8\) for FP64, and indices are 32-bit.
This is an algorithmic estimate. It is not measured DRAM traffic. If \(x\) is
gathered once per nonzero and is not reused from cache, the \(x\) term becomes
\(\mathrm{nnz}\cdot s\).

Because the flop count grows with \(\mathrm{nnz}\) while each nonzero still
requires index and value traffic, CSR SpMV is usually memory-sensitive. Cache
reuse of \(x\) depends on the sparsity pattern.

## 3. Floating-point accumulation

The correctness reference `cpu_reference` accumulates FP32 products in `double`
and FP64 products in `long double`, then stores the working precision. The
compute-only paths `cpu_serial_compute` and `cpu_openmp_compute` accumulate in
the working precision. CUDA kernels and the default cuSPARSE path also
accumulate in the working precision.

Floating-point addition is not associative. Different accumulation orders can
produce different roundoff, especially on long rows. Comparisons therefore use
a row-magnitude bound:

\[
| \hat y_i - y_i | \le \mathrm{atol} + \mathrm{rtol} \sum_k |A_{ik} x_k|.
\]

`max_abs_error` is the largest absolute difference. `max_rel_error` is the
largest absolute difference divided by that row magnitude when the magnitude is
positive. Conventional relative error against \(|y_i|\) is not the pass/fail
test, because cancellation can make \(|y_i|\) small.

NaN and infinity fail the comparison.

## 4. Parallel decompositions

**CPU serial compute.** One thread walks rows in order. Validation and output
allocation happen before the timed loop.

**CPU OpenMP.** Rows are independent. Static scheduling is used when
`max_row_nnz <= 8 * mean_row_nnz`. Dynamic scheduling with chunk 32 is used for
more irregular rows. The thread count comes from `--threads`, otherwise from
the OpenMP runtime. On Slurm, the benchmark also caps the request by
`SLURM_CPUS_PER_TASK` when that variable is set.

**CUDA thread-per-row.** One thread owns one row. This is simple. Neighboring
threads in a warp can take different loop trip counts, and a long row leaves
sibling lanes idle after shorter rows finish.

**CUDA warp-per-row.** One warp owns one row. Lanes stride through the row and
reduce with `__shfl_down_sync`. Consecutive lanes read consecutive CSR entries,
which is friendlier to coalescing than thread-per-row. Short rows waste lanes.

**CUDA short-rows.** Four rows share a warp, with 8 lanes per row. This mapping
is intended for short rows. Inactive lanes still participate in the
width-limited shuffle.

**Generated kernels.** `scripts/generate_spmv_kernels.py` emits two
deterministic variants: 8 lanes per row and 16 lanes per row. This is source
generation for a small family of mappings. It is not a compiler, DSL, MLIR
pipeline, or runtime autotuner.

**Adaptive dispatch.** `cuda_adaptive` uses an interpretable rule:

- if the longest row has at most 8 nonzeros, use short-rows
- else if the mean row length is at least 32, use warp-per-row
- else use thread-per-row

The thresholds follow the mapping widths. They were not tuned on the published
evaluation matrices. The heuristic can lose on a given matrix.

## 5. Relationship to the Python PDE experiments

The Python side of SparseSolveBench solves 2D Poisson, convection-diffusion,
and variable-diffusion systems with CG or restarted GMRES. Those Krylov methods
repeatedly apply a sparse operator. In the PDE matrices used here, that
operator is a structured sparse matrix-vector product.

This C++/CUDA work implements and measures SpMV. It does not currently replace
SciPy CG or GMRES with a GPU solver. A later integration could use the same CSR
SpMV inside CG for the SPD Poisson and variable-diffusion systems. Nonsymmetric
convection-diffusion would still need GMRES or another nonsymmetric Krylov
method, plus any chosen preconditioner.

## 6. Experimental methodology

The benchmark keeps four timing scopes:

- `kernel_event`: CUDA events around the resident SpMV
- `resident_wall`: host clock around repeated resident SpMV plus synchronization
- `per_call_wall`: H2D of \(x\), SpMV, D2H of \(y\), matrix resident
- `oneshot_wall`: allocation, matrix upload, optional cuSPARSE setup, and the
  product

CPU host times and CUDA-event times measure different execution scopes. A
kernel-only ratio is not an end-to-end speedup.

Each timed backend is checked against the high-precision CPU reference before
timing. A failed check aborts the run. Extra statistics, including p25/p75,
sample counts, compiler, commit, and matrix row-length summaries, are written
to a `.meta.json` sidecar. The CSV schema remains compatible with the historical
files.

Historical recorded GPU numbers belong to commit `207ca26` on a Quadro RTX 8000.
They used the serial CPU reference as the denominator. Later measurements should
compare GPU kernels with `cpu_serial_compute` or `cpu_openmp_compute`.

## 7. Limitations

- Indices are 32-bit.
- \(x\) and \(y\) aliasing is unsupported.
- Only FP32 and FP64 CSR SpMV are implemented.
- The adaptive rule is a heuristic.
- Generated kernels cover only two lane mappings.
- GPU results for the new kernels, CPU compute baselines, and expanded matrix
  set have not been collected on this Windows workstation because the CUDA
  toolkit is not installed here.
- Two historical matrices do not establish performance on other sparsity
  patterns or devices.

## 8. References

- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
- N. Bell and M. Garland, "Implementing Sparse Matrix-Vector Multiplication on
  Throughput-Oriented Processors," SC '09.
- NVIDIA, cuSPARSE documentation: https://docs.nvidia.com/cuda/cusparse/
- NVIDIA, CUDA Runtime API: https://docs.nvidia.com/cuda/cuda-runtime-api/
- R. F. Boisvert et al., Matrix Market, 1997.
- T. A. Davis and Y. Hu, The University of Florida Sparse Matrix Collection,
  ACM TOMS 38(1), 2011.

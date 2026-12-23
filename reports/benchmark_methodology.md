# Test and benchmark methodology

These rules apply to the C++/CUDA library and its benchmarks. The SpMM scopes and
error bound are in [spmm.md](spmm.md).

## Correctness tests

CPU tests cover known products, empty rows, irregular rows, rectangular
matrices, unsorted columns, duplicates, deterministic random inputs, skewed and
long-row generators, SHA-256 checksums, invalid CSR data, malformed Matrix
Market files, Poisson overflow guards, serial and OpenMP agreement with the
reference, BCSSTK14, adaptive dispatch cases, NaN/Inf comparison failures, and
aliasing rejection.

GPU tests, when a CUDA device is present, execute every GPU backend, including
zero-nnz custom kernels, and compare against the CPU reference and the other
GPU backends. `--backends custom` and `--backends cusparse` restrict that
suite to one backend group. Empty, skewed, long-row, and nondefault-stream
cases remain in every group. A zero-nnz cuSPARSE product is defined as a zero fill because
this project does not construct a cuSPARSE SpMV plan for a structurally empty
matrix. Skipped GPU tests return code 77. CTest treats that skip as a
non-failure. The Slurm job treats the same skip as a failure.

CPU SpMM tests live in `sparse_spmm_tests`. GPU SpMM and DSL tests live in
`sparse_spmm_gpu_tests` and also skip with code 77 when CUDA or a device is
unavailable. `--backends custom` and `--backends cusparse` restrict that
suite to one backend group. A CUDA Slurm job must execute those GPU tests on
a real device.

Comparisons use

```text
|candidate_i - reference_i| <= atol + rtol * sum_k |A_ik * x_k|
```

`max_rel_error` is the maximum row-magnitude-normalized error. It is not
conventional relative error against `|reference_i|`.

## Benchmark methodology

Timing scopes:

- `kernel_event`: CUDA events around resident SpMV
- `resident_wall`: host clock around repeated resident SpMV plus synchronization
- `per_call_wall`: H2D(`x`) + SpMV + D2H(`y`), matrix resident
- `oneshot_wall`: cold allocation, upload, optional cuSPARSE setup, and the product

CPU names:

- `cpu_reference`: validates CSR on every call and accumulates in higher precision
- `cpu_serial_compute`: validates once, reuses output storage, accumulates in the working precision
- `cpu_openmp_compute`: the same compute-only loop with OpenMP

New GPU-versus-CPU comparisons should use a compute-only CPU path as the
denominator. Historical CSVs used the name `cpu` for the serial reference.

Each reported time is a median, with sample standard deviation, minimum,
maximum, and, in the sidecar, p25/p75 and sample counts. One-shot timing uses
1 warm-up when the requested warm-up is positive. A failed correctness check
aborts the run.

The current cuSPARSE kernel path no longer calls `cusparseSetStream` inside
`multiply_prepared`. Custom-kernel benchmarks no longer create a cuSPARSE
handle. Those methodology changes mean new timings should not be mixed with
the historical CSVs without stating the revision.

Sidecar metadata is written next to the CSV as `<csv>.meta.json`. Each sidecar
records the run ID, suite role, Git SHA, dirty state captured at configure
time, CPU, OpenMP threads, CUDA runtime and driver versions, compiled CUDA
architectures, GPU model, compute capability, matrix checksum, and benchmark
parameters.

Matrix Market inputs are checksummed with SHA-256 of the file. Synthetic
matrices are checksummed with a little-endian CSR fingerprint. FP32 and FP64
fingerprints are stored separately.

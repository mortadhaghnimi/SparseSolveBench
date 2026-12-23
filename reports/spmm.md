# CSR SpMM

SparseSolveBench now multiplies a CSR matrix by a dense matrix:

\[
C = AB
\]

`B` is `ncols x width`, row-major, with leading dimension `ldb >= width`.
`C` is `nrows x width`, row-major, with leading dimension `ldc >= width`.
The packed APIs use `ldb = ldc = width`. Aliasing of `B` and `C` is rejected.
Width must be at least 1. Invalid benchmark arguments fail.

## API

- `cpu_spmm`: high-precision CPU reference
- `cuda_spmm_host(SpmmSchedule::ThreadPerRow, ...)`
- `cuda_spmm_host(SpmmSchedule::WarpPerRow, ...)`
- `cusparse_spmm_host`

The CUDA host wrappers allocate device buffers, launch on the given stream,
synchronize that stream, and copy `C` back. Launch functions do not
synchronize. Zero-nnz matrices return a zero `C`. Empty sparse rows produce a
zero output row.

Supported test widths include 1, 8, 16, 32, 64, and 128.

## Schedules

- Thread-per-row: one thread owns one sparse row and loops over features.
- Warp-per-row: one warp owns one sparse row, strides nonzeros by 32, and
  reduces each feature with shuffles.

Warp-per-row is intended for longer rows. Thread-per-row is the simpler
baseline. No SpMM schedule ranking is claimed without GPU measurements.

## Correctness

`compare_spmm` uses

```text
|C_if - ref_if| <= atol + rtol * sum_k |A_ik * B_kf|
```

FP32 defaults are `atol=1e-4`, `rtol=5e-4`. FP64 defaults are `atol=1e-12`,
`rtol=1e-10`. `max_rel_error` is scaled by that row-feature magnitude.

CPU tests cover rectangular matrices, empty rows, zero nnz, zero rows,
duplicates, leading dimensions, aliasing rejection, invalid widths, skewed
rows, and the listed widths. GPU tests live in `sparse_spmm_gpu_tests` and
skip with code 77 when CUDA or a device is unavailable. `--backends custom`
runs only custom GPU kernels. `--backends cusparse` runs only cuSPARSE.
`--backends all` keeps both groups and still checks every GPU result against
the CPU reference. Zero-nnz products remain a zero fill.

## Timing scopes

`spmm_benchmark` records:

- `cpu_compute`: host SpMM only
- `kernel_event`: CUDA events around resident SpMM, or around `cudaMemset` of
  `C` when cuSPARSE SpMM is skipped for `nnz=0`
- `resident_wall`: repeated resident work plus device synchronization
- `per_call_wall`: H2D(`B`) + the executed resident work + D2H(`C`)
- `oneshot_wall`: allocation, upload, optional cuSPARSE setup, and the product;
  for cuSPARSE `nnz=0` this is the documented host zero-fill path

The sidecar records the action that each scope actually timed.

Kernel time is not end-to-end latency. GPU timings were not collected on the
documentation workstation.

```bash
./build/cpp/spmm_benchmark --poisson 32 --width 32 --precision fp64 --impl cpu \
  --seed 20261221 --run-id local-cpu --csv results/spmm/cpu.csv
```

The CSV and sidecar record Git SHA, dirty state, GPU identity when present,
compute capability, CUDA runtime and driver versions, CSR fingerprint, width,
layout, precision, seed, warmup, repeats, run ID, and correctness status.

## Limitations

- Sparse-sparse SpGEMM is not implemented.
- Only row-major dense layouts are implemented.
- 32-bit indices limit problem size.
- CUDA SpMM compilation and execution were not verified on this workstation.

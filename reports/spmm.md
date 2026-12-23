# CSR SpMM

SparseSolveBench multiplies a CSR matrix by a dense matrix, `C = A B`. `B` is
`ncols x width` and `C` is `nrows x width`, both row-major with leading
dimensions `ldb, ldc >= width`. Aliasing of `B` and `C` is rejected.

## Schedules

| Name | One lane computes | Reads of each nonzero |
| --- | --- | ---: |
| `cuda_thread` | One row, all columns, one column at a time | `width` |
| `cuda_warp` | 1/32 of one row, all columns, one column at a time | `width` |
| `cuda_tiled1` | One row and 1 column | `width` |
| `cuda_tiled4` | One row and 4 adjacent columns | `ceil(width / 4)` |
| `cuda_tiled8` | One row and 8 adjacent columns | `ceil(width / 8)` |

In the tiled schedules the lanes of one row are neighbors. They read the same
nonzero at the same time, so the index and value loads are shared by the warp and
the reads of `B` cover one contiguous stretch of a row. The launcher rejects a
product `nrows * tiles` that does not fit the 32-bit lane index. The cuSPARSE
backend uses `cusparseSpMM` with `CUSPARSE_SPMM_ALG_DEFAULT`.

## Why the first kernels lost

At commit `ff3e393`, `cuda_thread` and `cuda_warp` were slower than cuSPARSE at
widths 32 and 128 on all three GPUs. Fastest custom kernel divided by cuSPARSE,
Poisson n=512, CUDA-event time:

| GPU | Precision | w=1 | w=8 | w=32 | w=128 |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 NVL | FP64 | 0.51 | 0.52 | 5.26 | 9.47 |
| H100 NVL | FP32 | 0.54 | 0.30 | 3.79 | 16.75 |
| Tesla V100S | FP64 | 0.84 | 1.31 | 3.84 | 3.71 |
| Tesla V100S | FP32 | 0.73 | 0.90 | 4.36 | 7.03 |
| Quadro RTX 8000 | FP64 | 0.66 | 2.01 | 10.78 | 9.09 |
| Quadro RTX 8000 | FP32 | 0.70 | 1.40 | 6.24 | 5.29 |

Raw rows: `results/clipper_ff3e393/<gpu>/spmm_poisson512.csv`. Width 1 was
measured only there, so there is no tiled result at width 1.

### Nsight Compute counters

Poisson n=512, FP64, width 32, commit `9f5c36e`, Nsight Compute 2025.2.1. Each
value is the median over the profiled launches. `ncu` fixes the clocks and replays
kernels, so its times must not be compared with the benchmark medians below. One
cuSPARSE call launches three kernels; its cost is their sum.

| Input | Kernel | ncu time (ms) | DRAM read (MB) | Instructions (M) | SM throughput (%) | Active lanes / 32 | Warp occupancy (%) | Registers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 NVL | thread | 1.059 | 1953.1 | 31.8 | 5 | 31.9 | 91 | 32 |
| H100 NVL | warp | 1.494 | 83.9 | 766.0 | 90 | 16.6 | 98 | 32 |
| H100 NVL | tile 1 | 0.119 | 83.9 | 44.0 | 65 | 32.0 | 89 | 32 |
| H100 NVL | tile 4 | 0.122 | 83.9 | 14.1 | 20 | 32.0 | 64 | 40 |
| H100 NVL | tile 8 | 0.216 | 83.9 | 8.7 | 7 | 32.0 | 53 | 48 |
| H100 NVL | cuSPARSE `matrix_scalar_multiply_kernel` | 0.0588 | 0.0 | 21.2 | 64 | 28.1 | 28 | 32 |
| H100 NVL | cuSPARSE `csr_partition_kernel` | 0.0116 | 1.1 | 0.3 | 5 | 32.0 | 19 | 16 |
| H100 NVL | cuSPARSE `csrmm_alg2_kernel` | 0.143 | 100.9 | 49.5 | 61 | 32.0 | 57 | 44 |
| Tesla V100S | thread | 5.023 | 3507.3 | 26.9 | 1 | 31.9 | 74 | 40 |
| Tesla V100S | warp | 2.010 | 83.9 | 714.9 | 89 | 15.8 | 97 | 32 |
| Tesla V100S | tile 1 | 0.241 | 83.9 | 43.2 | 45 | 32.0 | 89 | 32 |
| Tesla V100S | tile 4 | 0.311 | 86.3 | 13.4 | 11 | 32.0 | 66 | 40 |
| Tesla V100S | tile 8 | 0.403 | 129.3 | 8.5 | 5 | 32.0 | 54 | 48 |
| Tesla V100S | cuSPARSE `matrix_scalar_multiply_kernel` | 0.116 | 0.0 | 20.4 | 44 | 27.9 | 23 | 31 |
| Tesla V100S | cuSPARSE `csr_partition_kernel` | 0.0093 | 1.0 | 0.3 | 11 | 32.0 | 32 | 16 |
| Tesla V100S | cuSPARSE `csrmm_alg2_kernel` | 0.316 | 130.5 | 47.2 | 39 | 32.0 | 56 | 46 |
| Quadro RTX 8000 | thread | 9.533 | 3834.9 | 27.7 | 2 | 31.9 | 94 | 64 |
| Quadro RTX 8000 | warp | 11.13 | 357.5 | 706.0 | 84 | 15.6 | 98 | 40 |
| Quadro RTX 8000 | tile 1 | 0.422 | 99.4 | 42.7 | 58 | 32.0 | 89 | 62 |
| Quadro RTX 8000 | tile 4 | 0.390 | 139.8 | 13.5 | 61 | 32.0 | 86 | 64 |
| Quadro RTX 8000 | tile 8 | 0.643 | 192.9 | 8.5 | 38 | 32.0 | 91 | 64 |
| Quadro RTX 8000 | cuSPARSE `matrix_scalar_multiply_kernel` | 0.149 | 0.0 | 19.9 | 63 | 27.8 | 80 | 32 |
| Quadro RTX 8000 | cuSPARSE `csr_partition_kernel` | 0.0101 | 1.5 | 0.3 | 11 | 32.0 | 72 | 16 |
| Quadro RTX 8000 | cuSPARSE `csrmm_alg2_kernel` | 0.745 | 134.7 | 47.3 | 90 | 32.0 | 93 | 46 |

Observations:

- **Thread-per-row is limited by memory traffic.** It loops over columns outside
  the nonzero loop, so a row's data is read again for each column. On H100 it
  reads 1953 MB from DRAM where every tiled kernel reads 84 MB.
- **Warp-per-row is limited by instruction issue.** Its DRAM traffic on H100 is as
  low as the tiled kernels', but it issues 766 million warp instructions against
  44 million for `cuda_tiled1`, at 90% SM throughput. Rows have at
  most 5 nonzeros for 32 lanes, and on average 16.6 lanes are active.
- **Tiling removes both costs on all three GPUs.** On H100, tiles of 4 and 8 issue fewer instructions but use
  more registers in FP64 (40 and 48 against 32) and keep fewer warps
  resident. `cuda_tiled8` is slower than `cuda_tiled4` on H100 even with fewer
  instructions and the same DRAM traffic. On RTX 8000, DRAM reads grow with the tile
  size (99, 140 and 193 MB).

The full exports are in `results/suitesparse/<gpu>/ncu/`. `ptxas` reports no
spills for any SpMM kernel on the three architectures; the logs are
`results/suitesparse/<gpu>/ptxas_cuda_spmm.log`.

## Results after tiling

Commit `9f5c36e`, CUDA-event medians in ms, Poisson n=512, median of three
independent runs:

| GPU | Precision | Width | Thread | Warp | Tile 1 | Tile 4 | Tile 8 | cuSPARSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 NVL | FP64 | 8 | 0.0848 | 0.257 | 0.0373 | 0.0396 | 0.0583 | 0.159 |
| H100 NVL | FP64 | 32 | 0.932 | 0.924 | 0.106 | 0.101 | 0.154 | 0.177 |
| H100 NVL | FP64 | 128 | 4.781 | 3.595 | 0.392 | 0.305 | 0.517 | 0.382 |
| H100 NVL | FP32 | 8 | 0.0457 | 0.252 | 0.0330 | 0.0258 | 0.0333 | 0.150 |
| H100 NVL | FP32 | 32 | 0.629 | 0.904 | 0.0943 | 0.0562 | 0.0828 | 0.169 |
| H100 NVL | FP32 | 128 | 3.720 | 3.501 | 0.343 | 0.170 | 0.262 | 0.210 |
| Tesla V100S | FP64 | 8 | 1.060 | 0.427 | 0.0851 | 0.116 | 0.181 | 0.323 |
| Tesla V100S | FP64 | 32 | 5.048 | 1.594 | 0.237 | 0.266 | 0.351 | 0.416 |
| Tesla V100S | FP64 | 128 | 40.95 | 6.278 | 0.824 | 0.948 | 1.218 | 1.692 |
| Tesla V100S | FP32 | 8 | 0.288 | 0.415 | 0.0649 | 0.0656 | 0.112 | 0.311 |
| Tesla V100S | FP32 | 32 | 3.143 | 1.538 | 0.188 | 0.146 | 0.254 | 0.355 |
| Tesla V100S | FP32 | 128 | 17.83 | 6.039 | 0.652 | 0.492 | 0.909 | 0.865 |
| Quadro RTX 8000 | FP64 | 8 | 1.316 | 2.069 | 0.119 | 0.137 | 0.219 | 0.657 |
| Quadro RTX 8000 | FP64 | 32 | 9.834 | 8.230 | 0.358 | 0.377 | 0.575 | 0.731 |
| Quadro RTX 8000 | FP64 | 128 | 57.37 | 32.88 | 1.402 | 1.547 | 2.021 | 3.614 |
| Quadro RTX 8000 | FP32 | 8 | 0.416 | 0.768 | 0.0969 | 0.0801 | 0.116 | 0.366 |
| Quadro RTX 8000 | FP32 | 32 | 6.551 | 2.386 | 0.287 | 0.197 | 0.256 | 0.394 |
| Quadro RTX 8000 | FP32 | 128 | 39.49 | 9.431 | 1.111 | 0.746 | 0.953 | 1.801 |

With the best tile per row, the new kernels are 1.8 to 23.4 times faster than the
faster of the two old kernels, and faster than cuSPARSE in all 18 cases of this
matrix. `poisson512` is a tuning matrix with nearly constant row length, so it is
a favorable input. No single tile is best everywhere: 1 is best in most FP64 cases
and 4 in most FP32 cases. A tile of 8 is never the best.

Results on SuiteSparse matrices, including the cases where cuSPARSE wins, are in
[suitesparse_study.md](suitesparse_study.md).

## Correctness

Every timed product is first compared with the extended-precision `cpu_spmm`:

```text
|C_if - ref_if| <= atol + rtol * sum_k |A_ik * B_kf|
```

FP32 uses `atol=1e-4`, `rtol=5e-4`. FP64 uses `atol=1e-12`, `rtol=1e-10`. The GPU
suite covers rectangular and skewed matrices, empty rows, zero nnz, padded
leading dimensions with sentinel checks, and widths that are not multiples of the
tile (3, 7, 13). It rejects invalid tiles and lane-index overflow. GPU tests
return 77 (skipped) without a device; `--backends custom|cusparse|all` selects
the group under test.

At `9f5c36e` the suite passed on all three GPUs (1356 checks each, 0 failures).
Memcheck and racecheck found nothing in the custom kernels. cuSPARSE findings are
listed in [racecheck_investigation.md](racecheck_investigation.md).

## Timing scopes

- `cpu_compute`: host product only, OpenMP
- `kernel_event`: CUDA events around the resident product
- `resident_wall`: host clock around the resident product and synchronization
- `per_call_wall`: copy of `B` to the device, product, copy of `C` back
- `oneshot_wall`: allocation, upload, cuSPARSE setup if used, and the product

```bash
./build/cpp/spmm_benchmark --poisson 512 --width 8,32,128 --precision both \
  --impl cpu_openmp,cuda_thread,cuda_warp,cuda_tiled1,cuda_tiled4,cuda_tiled8,cusparse \
  --warmup 5 --repeats 10 --csv results/spmm/poisson512.csv
```

The CSV and its `.meta.jsonl` record the commit, worktree state, GPU, compute
capability, CUDA runtime and driver, matrix SHA-256 or CSR fingerprint, row
statistics, precision, width, warm-up and repeats.

## Limitations

- There is no load balancing across rows. One lane walks a whole row, so a single
  very long row sets the kernel time.
- `cuda_tiled*` has no automatic tile choice at run time. The study picks a tile
  from tuning matrices.
- Only row-major dense layouts and 32-bit indices are supported.
- cuSPARSE was measured with its default algorithm only.
- SpGEMM is not implemented.

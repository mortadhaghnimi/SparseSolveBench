# SparseSolveBench

[![Numerical Tests](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml/badge.svg)](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml)

C++17/CUDA kernels for CSR sparse matrix-vector (SpMV) and sparse-times-dense
(SpMM) products, measured against cuSPARSE on three GPU generations, and a small
compiler that lowers a typed SpMV DSL to CUDA.

| Area | What is implemented | Details |
| --- | --- | --- |
| SpMV | Thread-, sub-warp- and warp-per-row kernels, adaptive dispatch, serial and OpenMP CPU paths | [spmv_technical_report.md](reports/spmv_technical_report.md) |
| SpMM | Thread-per-row, warp-per-row and tiled-column kernels, OpenMP CPU path | [spmm.md](reports/spmm.md) |
| Compiler | DSL, typed IR, schedule validation, CUDA lowering for CSR SpMV | [dsl_compiler.md](reports/dsl_compiler.md) |
| Evaluation | Eight SuiteSparse matrices with separate tuning and held-out sets | [suitesparse_study.md](reports/suitesparse_study.md) |
| Validation | CPU reference checks, cuSPARSE comparison, Compute Sanitizer | [benchmark_methodology.md](reports/benchmark_methodology.md), [racecheck_investigation.md](reports/racecheck_investigation.md) |
| Compiler flags | `nvcc` and `ptxas` option study, register and spill counts | [compiler_optimization.md](reports/compiler_optimization.md) |

## Results

Measured at commit `9f5c36e` on H100 NVL, Tesla V100S and Quadro RTX 8000, clean
source, CUDA 12.9. CUDA-event kernel time in ms, median of three runs.

**SpMM, FP64, 32 columns, held-out matrices.** "Untiled" is the faster of the two
original kernels. "Tiled" is the tile size picked on separate tuning matrices.

| Matrix | H100 NVL untiled | H100 NVL tiled | H100 NVL cuSPARSE | Tesla V100S untiled | Tesla V100S tiled | Tesla V100S cuSPARSE | Quadro RTX 8000 untiled | Quadro RTX 8000 tiled | Quadro RTX 8000 cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 0.808 | 0.139 | 0.273 | 2.579 | 0.343 | 0.539 | 3.024 | 0.663 | 1.471 |
| `cop20k_A` | 0.677 | 0.109 | 1.626 | 3.024 | 0.384 | 2.887 | 4.739 | 0.593 | 2.959 |
| `webbase-1M` | 3.499 | 1.049 | 0.408 | 6.094 | 1.314 | 1.083 | 31.43 | 1.496 | 2.441 |
| `mc2depi` | 1.339 | 0.176 | 0.261 | 3.165 | 0.404 | 0.728 | 16.48 | 0.711 | 1.370 |
| `scircuit` | 0.619 | 0.124 | 0.143 | 1.066 | 0.234 | 0.325 | 5.379 | 0.320 | 0.553 |
| `lp_osa_60` | 67.92 | 25.17 | 0.305 | 112.7 | 28.68 | 0.582 | 38.97 | 15.32 | 1.044 |

- The tiled kernels beat cuSPARSE in 74 of 108 held-out cases across GPUs,
  precisions and widths. **cuSPARSE wins the other 34**, including every case of
  `lp_osa_60`, where one row holds 12% of the nonzeros.
- cuSPARSE is unusually slow on `cop20k_A`. The counters suggest a link to its
  block of 21349 empty rows, but this is not proven.
- For SpMV, `cuda_adaptive` beats cuSPARSE in only 9 of 36 held-out cases.
- Nsight counters explain the original SpMM losses. Thread-per-row read 23 times
  more DRAM than the tiled kernel, and warp-per-row issued 17 times more
  instructions (Poisson, 32 columns, FP64, H100).
- GPU tests passed on all three GPUs. Memcheck and racecheck are clean for the
  custom kernels. cuSPARSE racecheck reports 5 errors on V100S, and 5 errors and 1
  warning on RTX 8000. An earlier test suite also gave 3 warnings on H100.

All tables: [suitesparse_study.md](reports/suitesparse_study.md) and
[spmm.md](reports/spmm.md). Raw data: [results/suitesparse](results/suitesparse).

## Architecture

```text
Matrix Market / generators -> CSR loader and validation (cpp/src)
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
  CPU reference, serial,     CUDA kernels               cuSPARSE backend
  OpenMP (cpp/src)           (cpp/cuda/src)             (cpp/cuda/src)
        |                          ^                          |
        |            DSL -> typed IR -> schedule check        |
        |            -> CUDA source (compiler/)               |
        +--------------------------+--------------------------+
                                   |
       correctness check -> timing -> CSV + metadata (cpp/bench)
                                   |
        verify, archive, analyze (scripts/) -> results/, reports/
```

## Build and test

Requires CMake 3.20+ and a C++17 compiler. OpenMP is optional.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure

python -m pip install -r requirements.txt
python -m pytest -q
```

For GPUs, install the CUDA toolkit with cuSPARSE and pick the native
architecture: `70` for V100S (CUDA 12.x only, with `-DSPARSE_ENABLE_SM70=ON`), `75` for RTX 8000, `90` for H100.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
./build/cpp/sparse_gpu_tests && ./build/cpp/sparse_spmm_gpu_tests
```

Hosted CI runs the CPU build, address and undefined-behavior sanitizers, and the
Python tests. It has no GPU. GPU tests return 77 (skipped) without a device, and
the Slurm jobs treat a skip as a failure.

## Reproduce the measurements

```bash
python scripts/download_matrices.py --dest data/matrices \
  --manifest data/matrices/suitesparse_manifest.json     # SHA-256 verified

./build/cpp/spmm_benchmark --matrix data/matrices/cop20k_A.mtx \
  --width 8,32,128 --precision both \
  --impl cpu_openmp,cuda_thread,cuda_warp,cuda_tiled1,cuda_tiled4,cuda_tiled8,cusparse \
  --csv results/spmm/cop20k_A.csv
```

The full study (tests, sanitizers, SpMV and SpMM suites, `ptxas`, Nsight Compute)
is one Slurm job per GPU, submitted from a clean checkout:

```bash
sbatch --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,ARCHIVE_DIR=$HOME/ssmc \
  scripts/slurm_suitesparse_eval.sbatch
```

Profile one kernel with `scripts/profile_nsight.sh` (`--mode metrics` lists what
the GPU supports, `--mode ncu` writes `ncu_<impl>.ncu-rep` and a CSV). `nvcc -O`
only changes host code; device flags go through `-Xptxas`
([compiler_optimization.md](reports/compiler_optimization.md)).

## DSL example

```text
operation spmv
scalar fp64
index int32
format csr
schedule warp_per_row
lanes_per_row 32
reduction shuffle_down
block_size 128
index_base 0
nrows 1806
ncols 1806
```

```bash
PYTHONPATH=compiler python -m sparse_compiler compile examples/dsl/warp_fp64.dsl \
  --dump-ir --emit-cuda warp_fp64.cuh
```

The report follows this program from input to IR, generated kernel and `ptxas`
output. The compiler covers CSR SpMV only. It has no fusion or optimization
passes and does not use MLIR. TACO and cuTile are separate optional experiments
([external_compiler.md](reports/external_compiler.md),
[cutile_experiment.md](reports/cutile_experiment.md)).

## Measurement rules

- Every timed result is first checked against an extended-precision CPU
  reference: `|c - ref| <= atol + rtol * sum_k |a_ik * b_k|`. A failure aborts the run.
- Four timing scopes are kept apart: `kernel_event` (CUDA events),
  `resident_wall` (plus synchronization), `per_call_wall` (plus input and output
  copies) and `oneshot_wall` (plus allocation, upload and cuSPARSE setup).
- SpMM tile sizes are chosen on tuning matrices and reported unchanged on held-out
  matrices.
- Each result records the source commit, worktree state, GPU, driver, matrix
  checksum and CSR fingerprint.
- Jobs 864625, 864626 and 864627 were measured on a dirty worktree. They stay
  archived and must not be relabeled as clean-source measurements.

## Limitations

- **Skewed rows:** the custom kernels do not balance load across rows. One long row
  sets the kernel time, and cuSPARSE is far faster on `lp_osa_60`.
- **Adaptive SpMV:** the rule uses only the maximum and mean row length. It often
  misses the fastest available mapping.
- **Tile size:** chosen offline from tuning matrices. There is no run-time choice.
- **cuSPARSE:** measured with its default algorithms only. Racecheck reports hazards
  in its SpMV kernel on some GPUs. They are recorded as reported, separately from
  the custom kernels, which are clean
  ([racecheck_investigation.md](reports/racecheck_investigation.md)).
- **Profiling:** Nsight counters cover SpMM on four inputs. SpMV was not profiled.
- **Scope:** 32-bit indices, row-major dense matrices, single GPU. SpGEMM and A100
  were not done.

## Other contents

- [cross_architecture_study.md](reports/cross_architecture_study.md): earlier SpMV
  study on synthetic matrices (commit `e2d9933`).
- [clipper_validation.md](reports/clipper_validation.md) and
  [compiler_extensions_clipper.md](reports/compiler_extensions_clipper.md): cluster commands and recorded validation jobs.
- [technical_report.md](reports/technical_report.md): Python study of CG and GMRES
  on manufactured 2D PDE systems.
- Matrix sources and checksums: [manifest.json](data/matrices/manifest.json) and
  [suitesparse_manifest.json](data/matrices/suitesparse_manifest.json).

## References

- N. Bell and M. Garland, "Implementing Sparse Matrix-Vector Multiplication on
  Throughput-Oriented Processors," SC '09.
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
- T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix Collection,"
  ACM TOMS 38(1), 2011. Matrices are used under CC-BY 4.0
  ([sources](data/matrices/README.md)).
- NVIDIA [cuSPARSE](https://docs.nvidia.com/cuda/cusparse/) and
  [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) documentation.

Author: Mortadha Ghnimi.

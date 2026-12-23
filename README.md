# SparseSolveBench

[![Numerical Tests](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml/badge.svg)](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml)

SparseSolveBench is a C++17/CUDA library and benchmark for two CSR kernels: sparse
matrix-vector multiplication (SpMV) and sparse-times-dense multiplication (SpMM).
It compares several row-mapping and tiling schedules with cuSPARSE on Volta, Turing
and Hopper GPUs. A small compiler generates CUDA SpMV kernels from a typed DSL.

| Component | Implementations |
| --- | --- |
| [SpMV](reports/spmv_technical_report.md) | Thread-, sub-warp- and warp-per-row CUDA kernels, adaptive dispatch, serial and OpenMP CPU |
| [SpMM](reports/spmm.md) | Thread-per-row, warp-per-row and tiled-column CUDA kernels, OpenMP CPU |
| [DSL compiler](reports/dsl_compiler.md) | Typed IR, schedule validation and CUDA code generation for CSR SpMV |
| Reference backends | cuSPARSE generic API, extended-precision CPU reference |

## Quick Start

Requirements: CMake 3.20 or later and a C++17 compiler. OpenMP is optional. GPU
backends need the CUDA Toolkit, including cuSPARSE.

**CPU only**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

**With CUDA** (H100 shown; see [CUDA support](#cuda-support) for other GPUs)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
./build/cpp/sparse_gpu_tests && ./build/cpp/sparse_spmm_gpu_tests
```

If CMake finds no CUDA compiler, it builds the CPU library only. Check that the
configure output includes `CUDA toolkit found`.

**Run a benchmark.** `--impl all` runs the CPU backends and, when a CUDA device is
available, the main CUDA kernels and cuSPARSE. Each result is checked against the CPU
reference:

```bash
./build/cpp/spmv_benchmark --poisson 256 --precision fp64 --impl all \
  --csv results/spmv/quickstart.csv
```

**Python tools and tests** (Python 3.10 or later)

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Results

Measured at commit `9f5c36e` from a clean source tree with CUDA 12.9. Matrices are
from SuiteSparse. Tile sizes were chosen on separate tuning matrices, and only
held-out matrices are counted here.

| GPU | SpMM: tiled kernel faster than cuSPARSE | SpMV: `cuda_adaptive` faster than cuSPARSE |
| --- | ---: | ---: |
| H100 NVL | 19 of 36 cases | 4 of 12 cases |
| Tesla V100S | 26 of 36 cases | 3 of 12 cases |
| Quadro RTX 8000 | 29 of 36 cases | 2 of 12 cases |
| **Total** | **74 of 108** | **9 of 36** |

cuSPARSE is faster in the other 34 SpMM cases and 27 SpMV cases. The next table shows
SpMM with 32 columns in FP64, as **original / tiled / cuSPARSE** kernel time in ms:

| Matrix | H100 NVL | Tesla V100S | Quadro RTX 8000 |
| --- | ---: | ---: | ---: |
| `pdb1HYS` | 0.808 / **0.139** / 0.273 | 2.579 / **0.343** / 0.539 | 3.024 / **0.663** / 1.471 |
| `cop20k_A` | 0.677 / **0.109** / 1.626 | 3.024 / **0.384** / 2.887 | 4.739 / **0.593** / 2.959 |
| `webbase-1M` | 3.499 / 1.049 / **0.408** | 6.094 / 1.314 / **1.083** | 31.43 / **1.496** / 2.441 |
| `mc2depi` | 1.339 / **0.176** / 0.261 | 3.165 / **0.404** / 0.728 | 16.48 / **0.711** / 1.370 |
| `scircuit` | 0.619 / **0.124** / 0.143 | 1.066 / **0.234** / 0.325 | 5.379 / **0.320** / 0.553 |
| `lp_osa_60` | 67.92 / 25.17 / **0.305** | 112.7 / 28.68 / **0.582** | 38.97 / 15.32 / **1.044** |

Times are CUDA-event medians over three independent runs. "Original" is the faster
of the thread-per-row and warp-per-row kernels. Bold marks the fastest.

- **Skewed rows favor cuSPARSE.** It wins every `lp_osa_60` case, where one row holds
  12% of the nonzeros.
- **`cop20k_A` is a special case.** cuSPARSE is unusually slow on it. The counters
  suggest a link to its block of 21349 empty rows, but this is not proven.
- **Why the original SpMM kernels were slow.** On Poisson with 32 columns (FP64,
  H100), thread-per-row read 23 times more DRAM than the tiled kernel, and
  warp-per-row issued 17 times more instructions.

Full tables, including FP32, other widths and wall-clock scopes:
[suitesparse_study.md](reports/suitesparse_study.md). Counters and the tiling study:
[spmm.md](reports/spmm.md). Raw data: [results/suitesparse](results/suitesparse).

## Architecture

```text
Matrix Market files, generators        DSL program
              |                             |
              v                             v
  CSR loader and validation       typed IR, schedule check
              |                             |
              |                             v
              |                   generated CUDA kernels
              |                             |
              v                             v
  +------------------------------------------------------+
  |  CPU backends   |   CUDA kernels   |   cuSPARSE      |
  +------------------------------------------------------+
              |
              v
  correctness check -> timing -> CSV and metadata -> reports
```

| Path | Contents |
| --- | --- |
| `cpp/include`, `cpp/src` | CSR storage, Matrix Market loader, CPU backends, error checks |
| `cpp/cuda` | CUDA kernels and cuSPARSE backends |
| `cpp/bench`, `cpp/tests` | `spmv_benchmark`, `spmm_benchmark`, CPU and GPU tests |
| `compiler`, `examples/dsl` | DSL compiler and example programs |
| `scripts` | Matrix download, profiling, Slurm jobs, archiving and analysis |
| `data`, `results`, `reports` | Matrix manifests, raw measurements and written analysis |

## CUDA support

| GPU | Compute capability | `CMAKE_CUDA_ARCHITECTURES` | Status |
| --- | ---: | ---: | --- |
| H100 NVL | 9.0 | `90` | Tested and measured |
| Quadro RTX 8000 | 7.5 | `75` | Tested and measured |
| Tesla V100S | 7.0 | `70` | Tested and measured; needs CUDA 12.x |
| A100 | 8.0 | `80` | Build option only; not tested |

The tested toolchain is CUDA 12.9 with GCC 13.3. Without an explicit architecture,
the build targets `75` and `90`. CUDA 13 removed offline compilation for Volta, so
the build rejects `70` with that toolkit.

`nvcc -O` sets host optimization only. Device flags go through `-Xptxas`; see the
[compiler flag study](reports/compiler_optimization.md).

## Sparse DSL

A program selects the scalar type and a launch schedule for CSR SpMV:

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

The compiler rejects inconsistent schedules before it emits code. It selects among
fixed kernel templates for thread-, sub-warp- and warp-per-row SpMV. It does not
support SpMM, operation fusion, IR optimization passes or MLIR.
[dsl_compiler.md](reports/dsl_compiler.md) follows this example from the DSL to
`ptxas` output. [TACO](reports/external_compiler.md) and
[cuTile](reports/cutile_experiment.md) are separate, optional experiments.

## Validation

- **Correctness:** each timed result is first checked against an extended-precision
  CPU reference, `|c - ref| <= atol + rtol * sum_k |a_ik * b_k|`. A failure aborts
  the run.
- **Tests:** the CPU and GPU suites passed on all three GPUs. Hosted CI has no GPU. It
  runs the CPU build, address and undefined-behavior sanitizers, and the Python
  tests. GPU tests return 77 (skipped) without a device, and the Slurm jobs treat a
  skip as a failure.
- **Compute Sanitizer:** memcheck and racecheck are clean for the custom kernels.
  Racecheck of the cuSPARSE SpMV kernel reports 5 errors on V100S, and 5 errors and
  1 warning on RTX 8000. An earlier test suite also gave 3 warnings on H100. These
  findings are [recorded as reported](reports/racecheck_investigation.md).
- **Timing scopes:** `kernel_event` (CUDA events), `resident_wall` (adds
  synchronization), `per_call_wall` (adds input and output copies) and `oneshot_wall`
  (adds allocation, upload and cuSPARSE setup) are reported separately.
- **Provenance:** results record the source commit, worktree state, GPU, driver,
  matrix checksum and CSR fingerprint. Jobs 864625, 864626 and 864627 ran on a
  dirty worktree. They stay archived and must not be relabeled as clean-source measurements.

See [benchmark_methodology.md](reports/benchmark_methodology.md) for details.

## Reproducing the measurements

Download the matrices (SHA-256 verified) and run one SpMM comparison:

```bash
python scripts/download_matrices.py --dest data/matrices \
  --manifest data/matrices/suitesparse_manifest.json --archive-dir "$HOME/ssmc"

./build/cpp/spmm_benchmark --matrix data/matrices/cop20k_A.mtx \
  --width 8,32,128 --precision both \
  --impl cpu_openmp,cuda_thread,cuda_warp,cuda_tiled1,cuda_tiled4,cuda_tiled8,cusparse \
  --csv results/spmm/cop20k_A.csv
```

The full study is one Slurm job per GPU, submitted from a clean checkout. It reads the
matrix archives saved by the download step and runs the tests, sanitizers, SpMV and
SpMM suites, `ptxas` and Nsight Compute:

```bash
sbatch --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,ARCHIVE_DIR=$HOME/ssmc \
  scripts/slurm_suitesparse_eval.sbatch
```

[suitesparse_study.md](reports/suitesparse_study.md#reproduce) has the settings for
the other GPUs and the verification and analysis steps. To profile a single kernel,
use `scripts/profile_nsight.sh`: `--mode metrics` lists the metrics the GPU supports,
and `--mode ncu` writes `ncu_<impl>.ncu-rep` and a CSV.

## Limitations

- Custom kernels do not balance load across rows. One long row can set the kernel time.
- The adaptive SpMV rule uses only the maximum and mean row length, and often misses
  the fastest available mapping.
- SpMM tile size is chosen offline. There is no run-time selection.
- cuSPARSE was measured with its default algorithms only.
- Nsight counters cover SpMM on four inputs. SpMV was not profiled.
- Indices are 32-bit, dense matrices are row-major, and execution is single-GPU.
- SpGEMM is not implemented.

## Documentation

| Topic | Report |
| --- | --- |
| SuiteSparse evaluation, SpMV and SpMM | [suitesparse_study.md](reports/suitesparse_study.md) |
| SpMM schedules, tiling and Nsight counters | [spmm.md](reports/spmm.md) |
| SpMV kernels and byte model | [spmv_technical_report.md](reports/spmv_technical_report.md) |
| DSL, IR and CUDA lowering | [dsl_compiler.md](reports/dsl_compiler.md) |
| `nvcc` and `ptxas` flags, registers and spills | [compiler_optimization.md](reports/compiler_optimization.md) |
| Tests, error bounds and timing | [benchmark_methodology.md](reports/benchmark_methodology.md) |
| Racecheck findings | [racecheck_investigation.md](reports/racecheck_investigation.md) |
| Earlier SpMV study on synthetic matrices (commit `e2d9933`) | [cross_architecture_study.md](reports/cross_architecture_study.md) |
| Cluster commands and recorded jobs | [clipper_validation.md](reports/clipper_validation.md), [compiler_extensions_clipper.md](reports/compiler_extensions_clipper.md) |
| Python study of CG and GMRES on 2D PDE systems | [technical_report.md](reports/technical_report.md) |
| Multigrid and Newton-Krylov on a nonlinear PDE | [nonlinear_multigrid.md](reports/nonlinear_multigrid.md) |
| Matrix sources, checksums and citation | [data/matrices](data/matrices/README.md), [manifest.json](data/matrices/manifest.json), [suitesparse_manifest.json](data/matrices/suitesparse_manifest.json) |

## References

- N. Bell and M. Garland, "Implementing Sparse Matrix-Vector Multiplication on
  Throughput-Oriented Processors," SC '09.
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
- T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix Collection,"
  ACM TOMS 38(1), 2011. Matrices are used under CC-BY 4.0.
- NVIDIA [cuSPARSE](https://docs.nvidia.com/cuda/cusparse/) and
  [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)
  documentation.

Author: Mortadha Ghnimi.

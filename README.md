# SparseSolveBench
[![Numerical Tests](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml/badge.svg)](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml)

A reproducible benchmark of sparse linear solvers and preconditioners for two-dimensional PDEs. The experiments compare convergence, setup cost, solve time and factorization fill using controlled problems with known manufactured solutions.

Built with Python, NumPy and SciPy. The focus is on interpreting solver behavior and reproducing the measurements on a local machine.

## Results at a glance

The baseline contains 64 configurations for Poisson and convection–diffusion problems. A separate variable-coefficient experiment adds 24 configurations.

For variable diffusion on a 96 × 96 interior grid, CG required the following iterations at a relative tolerance of 1e-10.

| Coefficient parameter c | No preconditioner | Jacobi |
| --- | ---: | ---: |
| 0 | 264 | 264 |
| 9 | 539 | 348 |
| 99 | 678 | 366 |

The coefficient is a(x, y) = 1 + cx. At c = 99, Jacobi reduced the iteration count by about 46% for this manufactured problem. The constant-coefficient case provides a useful control. Results depend on the problem, right-hand side and tolerance.

![Convection–diffusion convergence](figures/convdiff_convergence.png)

## Experiments

- **Poisson:** five-point finite differences on a uniform square grid with homogeneous Dirichlet boundaries. CG is tested with and without Jacobi.
- **Convection–diffusion:** upwind and centered discretizations of a nonsymmetric operator. Restarted GMRES is compared with no preconditioner, Jacobi and two ILU settings.
- **Variable diffusion:** a conservative face-flux discretization of `-div(a grad u) = f`. Shared face coefficients preserve symmetry. Positive coefficients and homogeneous Dirichlet boundaries give an SPD system suitable for CG.

The forcing terms are derived from a smooth manufactured solution. The benchmark records true residuals and solution errors. For the baseline, setup and solve times are reported separately, along with ILU fill and GMRES restart counts.

## Run locally

Requires Python 3.10 or later.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell, instead
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Run from the repository root.

```bash
# Baseline benchmark and figures
python -m src.benchmark

# Separate variable-coefficient experiment
python -m src.variable_benchmark
```

The benchmark writes outputs under `results/` and may overwrite the checked-in measurements. Copy those files first if you want to retain the original run. Timing depends on hardware, library versions and background load.

## Results and documentation

- [Baseline results](results/benchmark_results.csv) and [environment](results/environment.json)
- [Convergence traces](results/convergence_traces.json)
- [Variable-coefficient results](results/variable_diffusion.csv) and [experiment notes](reports/variable_diffusion.md)
- [Technical report](reports/technical_report.md) and [final review](FINAL_REVIEW.md)
- [Time breakdown](figures/convdiff_time_breakdown.png) and [Poisson iterations](figures/poisson_iterations.png)

The baseline timings were collected on a four-core Windows laptop under concurrent CPU load. Baseline total time is the sum of independently measured median setup and solve times. ILU setup includes conversion to CSC. The variable-coefficient timings use a separate procedure and should not be compared directly with the baseline timings.

## Project layout

```text
src/                    Problem builders, solvers and benchmark runners
tests/                  Numerical and regression tests
results/                CSV and JSON outputs
figures/                Generated plots
reports/                Mathematical and experimental notes
cpp/                    C++/CUDA CSR library, tests and SpMV benchmark
scripts/                Slurm and Compute Sanitizer helpers
```

## Scope

The experiments use structured 2D grids and manufactured solutions. They do not test nonlinear multiphysics systems or establish performance on distributed hardware. ILU results reflect the SciPy implementation and the tested machine. Future work could include anisotropic operators, multigrid, multiple right-hand sides and compiled backends.

## C++/CUDA CSR SpMV

This repository also contains a C++17 compressed sparse row (CSR) SpMV stack for CPU, custom CUDA kernels and a cuSPARSE reference. The Python experiments and historical files under `results/` are unchanged.

### What was implemented

- CSR matrix storage with validation of dimensions, row offsets and column indices
- CPU reference SpMV in FP32 and FP64
- Matrix Market loading for real sparse matrices, including symmetric expansion
- Deterministic synthetic generators: identity, 2D Poisson, rectangular bands and irregular random sparsity
- CUDA thread-per-row and warp-per-row SpMV kernels
- cuSPARSE generic-API SpMV used as the vendor reference
- Automated correctness tests and a standalone benchmark executable

### How CSR SpMV works

A CSR matrix stores three arrays: `values`, `col_indices` and `row_offsets`. Row `i` occupies indices `[row_offsets[i], row_offsets[i+1])`. The product `y = A x` is

```text
for i in 0 .. nrows-1:
    y[i] = sum(values[k] * x[col_indices[k]] for k in row_offsets[i] .. row_offsets[i+1]-1)
```

Empty rows contribute `y[i] = 0`. Rectangular matrices are allowed: `x` has length `ncols` and `y` has length `nrows`. Column indices in a row do not have to be sorted for the reference product.

### Custom CUDA kernels

- **Thread-per-row.** One thread owns one matrix row and walks that row's nonzeros. This is simple and correct for irregular row lengths, but long rows leave neighboring threads idle.
- **Warp-per-row.** One warp of 32 threads owns one row. Lane `ℓ` processes nonzeros `start+ℓ, start+ℓ+32, ...`, then a `__shfl_down_sync` reduction writes `y[i]` from lane 0. Empty rows and rows shorter than a warp are handled naturally.

Both kernels read the CSR row bounds instead of assuming a constant row length. Device buffers use RAII, and CUDA/cuSPARSE calls are checked.

The cuSPARSE path uses `cusparseCreateCsr`, dense vector descriptors and `cusparseSpMV` with `CUSPARSE_SPMV_ALG_DEFAULT`. Custom kernels and cuSPARSE consume the same CSR arrays, vectors and precision.

### Correctness checks

CPU tests cover known products, empty rows, irregular rows, rectangular matrices, unsorted columns, deterministic random cases, invalid CSR inputs, Matrix Market files and zero-sized dimensions. GPU tests compare CPU, both custom kernels and cuSPARSE on the same inputs.

Comparisons use mixed absolute/relative tolerances:

```text
|candidate - reference| <= atol + rtol * |reference|
```

FP64 checks are tighter than FP32 checks because accumulation order differs across CPU, CUDA and cuSPARSE. CPU tests do not require a CUDA device. If GPU tests are built without a visible device, they print `SKIPPED` and return the CTest skip code 77.

### Benchmark timing

`spmv_benchmark` reports median times after warm-up runs and repeated measurements.

- CPU: `std::chrono::steady_clock` around the reference SpMV
- GPU kernel: CUDA events around the SpMV launch, with synchronization
- GPU H2D: CUDA events around the transfer of `x` after the matrix is already resident
- GPU D2H: CUDA events around the transfer of `y`
- GPU end-to-end: CUDA events spanning H2D(`x`) + kernel + D2H(`y`)
- One-time matrix upload is recorded separately as `matrix_h2d_ms`

CSV rows include device name, implementation, precision, dimensions, nnz and the timing columns. No speedup is claimed until those measurements have been collected on the target GPU.

### Build and run

CPU-only builds need CMake 3.20+ and a C++17 compiler. CUDA builds also need the CUDA toolkit, including cuSPARSE. On Windows, CUDA compilation requires the MSVC toolchain.

Linux CPU or CUDA:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cpp/sparse_cpu_tests
./build/cpp/sparse_gpu_tests
./build/cpp/spmv_benchmark --poisson 64 --precision both --impl all --csv results/spmv/spmv_benchmark.csv
```

Linux CPU-only:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Windows CPU-only with MinGW and Ninja:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build
ctest --test-dir build --output-on-failure
.\build\cpp\sparse_cpu_tests.exe
.\build\cpp\spmv_benchmark.exe --poisson 64 --precision fp64 --impl cpu --csv results\spmv\spmv_cpu.csv
```

Windows CUDA with Visual Studio and the CUDA toolkit:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

A Matrix Market file can be passed with `--matrix path/to/matrix.mtx`.

### GPU tests, sanitizer and Slurm

GitHub-hosted CI builds and runs the CPU C++ tests only. GPU validation is local or on a cluster:

```bash
./build/cpp/sparse_gpu_tests
compute-sanitizer --tool memcheck ./build/cpp/sparse_gpu_tests
bash scripts/run_compute_sanitizer.sh
```

`scripts/slurm_gpu_benchmark.sbatch` is a portable Slurm template. Pass the partition, GPU resource and time limit at submit time, and set `CUDA_MODULE` and `OUTPUT_DIR` for the target cluster.

```bash
export CUDA_MODULE=cuda
export OUTPUT_DIR="$PWD/results/spmv"
sbatch --partition="$PARTITION" --gres="$GPU_GRES" --time="$TIME_LIMIT" \
       --export=ALL scripts/slurm_gpu_benchmark.sbatch
```

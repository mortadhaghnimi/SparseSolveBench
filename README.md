# SparseSolveBench

[![Numerical Tests](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml/badge.svg)](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml)

A reproducible benchmark of sparse linear solvers and preconditioners for two-dimensional PDEs. The experiments compare convergence, setup cost, solve time and factorization fill using controlled problems with known manufactured solutions.

Built with Python, NumPy and SciPy. The focus is on interpreting solver behavior and reproducing the measurements on a local machine.

The repository also contains a C++17 CSR SpMV stack with custom CUDA kernels, a cuSPARSE generic-API reference, and CPU/GPU correctness checks. The latest recorded measurements are summarized below.

## C++/CUDA SpMV summary

The latest files [results/spmv/rtx8000_207ca26/bcsstk14.csv](results/spmv/rtx8000_207ca26/bcsstk14.csv) and [results/spmv/rtx8000_207ca26/poisson256.csv](results/spmv/rtx8000_207ca26/poisson256.csv) report median times from commit `207ca26` on a Quadro RTX 8000 and a serial CPU SpMV reference on an Intel Xeon Gold 6230 on the same node. Kernel, resident and per-call timings use 10 warm-up iterations and 50 repeats. One-shot timing uses 1 warm-up and 50 repeats. Every recorded row has `correctness_passed=1`.

Kernel speedup below is the serial CPU reference median divided by the GPU `kernel_event` median. That ratio compares a host CPU SpMV with a device-resident CUDA or cuSPARSE kernel. It is a kernel-only comparison. Host-visible latency is reported separately.

| Case | Precision | Fastest recorded kernel | Kernel median (ms) | Kernel speedup vs CPU reference | cuSPARSE kernel median (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| BCSSTK14, 1806 × 1806, nnz 63454 | FP64 | warp-per-row | 0.009824 | 12.59× | 0.016432 |
| Poisson n=256, 65536 × 65536, nnz 326656 | FP64 | thread-per-row | 0.01112 | 64.73× | 0.025408 |

The serial CPU reference medians for those FP64 cases are 0.123698 ms on BCSSTK14 and 0.719818 ms on Poisson n=256. Host-visible latency is larger than the kernel time. For Poisson n=256 FP64, thread-per-row `per_call_wall` is 0.11374 ms, including H2D of `x`, SpMV and D2H of `y` with the matrix resident. That per-call median is still faster than the CPU reference. The corresponding `oneshot_wall` median is 2.04002 ms. One-shot timing uses 1 warm-up and 50 repeats, and includes allocation, matrix upload and the output copy; that cold-start time is slower than the serial CPU reference.

These two cases do not establish performance on other sparsity patterns or devices. Full kernel, resident, per-call and one-shot tables are in [Recorded GPU results](#recorded-gpu-results). Earlier RTX 8000 CSVs remain in [bcsstk14_timed_v2.csv](results/spmv/bcsstk14_timed_v2.csv) and [poisson256_timed_v2.csv](results/spmv/poisson256_timed_v2.csv). BCSSTK14 is taken from the NIST Matrix Market archive; see [data/matrices/README.md](data/matrices/README.md).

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
- Latest SpMV timings: [BCSSTK14](results/spmv/rtx8000_207ca26/bcsstk14.csv) and [Poisson n=256](results/spmv/rtx8000_207ca26/poisson256.csv) from commit `207ca26`
- Historical SpMV timings: [BCSSTK14 v2](results/spmv/bcsstk14_timed_v2.csv) and [Poisson n=256 v2](results/spmv/poisson256_timed_v2.csv)

The baseline timings were collected on a four-core Windows laptop under concurrent CPU load. Baseline total time is the sum of independently measured median setup and solve times. ILU setup includes conversion to CSC. The variable-coefficient timings use a separate procedure and should not be compared directly with the baseline timings.

## Project layout

```text
src/                    Problem builders, solvers and benchmark runners
tests/                  Numerical and regression tests
results/                CSV and JSON outputs
figures/                Generated plots
reports/                Mathematical and experimental notes
cpp/                    C++/CUDA CSR library, tests and SpMV benchmark
data/matrices/          BCSSTK14 Matrix Market input
scripts/                Slurm and Compute Sanitizer helpers
```

## Scope

The Python experiments use structured 2D grids and manufactured solutions. They do not test nonlinear multiphysics systems or establish performance on distributed hardware. ILU results reflect the SciPy implementation and the tested machine. The C++/CUDA SpMV section below reports compiled CPU and GPU measurements for two matrices.

## C++/CUDA CSR SpMV

The compiled stack implements CSR SpMV in C++17 for CPU, custom CUDA kernels and cuSPARSE. Python experiments and historical result files remain unchanged. A short summary is at the top of this README.

### What was implemented

- CSR matrix storage with validation of dimensions, row offsets and column indices
- Serial CPU reference SpMV in FP32 and FP64
- Matrix Market loading for real sparse matrices, including symmetric expansion
- Deterministic synthetic generators: identity, 2D Poisson, rectangular bands and irregular random sparsity. Poisson generation rejects grid sizes whose dimension or nnz would overflow 32-bit CSR indices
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

CPU tests cover known products, empty rows, irregular rows, rectangular matrices, unsorted columns, deterministic random cases, invalid CSR inputs, Matrix Market files, zero-sized dimensions and BCSSTK14. GPU tests compare every GPU backend with the CPU reference on the same inputs, including BCSSTK14.

The benchmark also verifies each backend against the CPU reference before timing and again after the timed GPU runs. A failed check aborts the run, so timings are not reported for an incorrect product.

SpMV comparisons use a row-magnitude scale:

```text
|candidate_i - reference_i| <= atol + rtol * sum_k |A_ik * x_k|
```

`max_rel_error` in the CSV is the maximum, over rows, of `|candidate_i - reference_i| / sum_k |A_ik * x_k|` when that row magnitude is positive. It is normalized by the row magnitude. This remains meaningful when cancellation makes the reference value small. `max_abs_error` is the maximum absolute difference.

FP64 checks are tighter than FP32 checks because accumulation order differs across CPU, CUDA and cuSPARSE. CPU tests do not require a CUDA device. If GPU tests are built without a visible device, they print `SKIPPED` and return the CTest skip code 77. CTest treats that skip as a non-failure. The Slurm GPU job treats the same skip as a failure.

### Benchmark timing

`spmv_benchmark` uses warm-up runs and repeated trials. Each reported time is a median, with sample standard deviation, minimum and maximum as variability measures. The recorded GPU runs used 10 warm-up iterations and 50 repeats for kernel, resident and per-call timings. One-shot timing uses 1 warm-up and 50 repeats.

GPU measurements are separated and labeled as follows:

- **`kernel_event`**: CUDA events around the SpMV kernel or `cusparseSpMV` call only. The CSR matrix, `x` and `y` are already on the device. Descriptor setup is outside the timed region.
- **`resident_wall`**: host `steady_clock` around one resident SpMV plus `cudaDeviceSynchronize`. This is the host-visible cost of repeated SpMV after setup.
- **`per_call_wall`**: host clock around H2D(`x`) + SpMV + D2H(`y`), with `cudaDeviceSynchronize`. The matrix remains resident. Setup is excluded.
- **`oneshot_wall`**: host clock around a cold execution that allocates device buffers, uploads the CSR matrix, performs cuSPARSE handle/descriptor/workspace setup when that backend is selected, copies `x`, runs SpMV and copies `y` back. One-shot timing uses 1 warm-up and 50 repeats.

Pinned host buffers are used for the timed vector transfers. CUDA-event H2D and D2H times are also recorded for the per-call path.

The CPU measurement is a serial host reference used for correctness. Each timed CPU call is `cpu_spmv`, measured with `std::chrono::steady_clock`. That call validates the CSR arrays, checks that `x` has length `ncols`, allocates or resets `y`, then walks each row. FP32 accumulation uses `double`; FP64 accumulation uses `long double`. The result is stored back in the working precision. The implementation is a scalar loop. The recorded CPU time includes CSR validation and the higher-precision accumulator. After timing, the CPU output is compared with itself, so the CPU correctness row is a self-check. The three GPU wall-clock labels apply to GPU paths only; those CSV columns repeat the same CPU host-clock statistics.

CSV rows include device name, implementation, precision, dimensions, nnz, correctness status, error maxima and the labeled timing columns. Historical Python results under `results/` are not modified. Earlier SpMV CSV files used a different schema and should not be mixed with these measurements.

### Recorded GPU results

The tables below use the median times in [results/spmv/rtx8000_207ca26/bcsstk14.csv](results/spmv/rtx8000_207ca26/bcsstk14.csv) and [results/spmv/rtx8000_207ca26/poisson256.csv](results/spmv/rtx8000_207ca26/poisson256.csv). Kernel, resident and per-call timings used 10 warm-up iterations and 50 timed repeats on a Quadro RTX 8000. One-shot timing uses 1 warm-up and 50 repeats. The CPU reference ran on an Intel Xeon Gold 6230 on the same node. Kernel speedup is the serial CPU reference median divided by the GPU `kernel_event` median for the same matrix and precision. CPU times are host-clock measurements of the serial reference SpMV. GPU kernel times are CUDA events and exclude transfers.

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

BCSSTK14 is 1806 × 1806 with 63454 CSR nonzeros after symmetric expansion. Poisson n=256 is 65536 × 65536 with 326656 nonzeros. Every recorded row has `correctness_passed=1`.

Kernel speedup is a device-resident comparison. Host-visible latency is the host wall-clock cost of repeated or cold SpMV. The same CSVs record those medians:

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

**Resident** time is repeated SpMV after the matrix and vectors are already on the device. **Per-call** time adds H2D of `x` and D2H of `y` with the matrix kept resident. **One-shot** time starts from a cold device state and includes allocation, matrix upload, optional cuSPARSE setup, the SpMV and the output copy. One-shot timing uses 1 warm-up and 50 repeats. On these two matrices, GPU per-call medians remain faster than the serial CPU reference, while one-shot GPU medians are slower because setup dominates a single product.

Warp-per-row is the fastest recorded kernel on BCSSTK14. Thread-per-row is the fastest recorded kernel on the regular 5-point Poisson matrix. Those rankings are specific to these inputs and this GPU.

Earlier RTX 8000 measurements remain in [bcsstk14_timed_v2.csv](results/spmv/bcsstk14_timed_v2.csv) and [poisson256_timed_v2.csv](results/spmv/poisson256_timed_v2.csv). Those historical files keep their original values and are not mixed with the commit `207ca26` tables above.

### Validation note

Clipper validation of commit `207ca26` used CUDA 12.9 and a Quadro RTX 8000. The reported outcome was 89 CPU checks, 60 GPU checks, zero failures, and Compute Sanitizer with 0 errors. The CPU suite reports 91 checks on a CPU-only build because two CUDA-unavailable dispatch checks run only when no GPU backend is present. The copied result directory contains the benchmark CSVs. Test and sanitizer logs were not copied with those CSVs. CUDA 12.9 is recorded here from that validation report; the CSV files themselves store the device name and timings.

### Numerical verification

The timed runs compared every backend with the CPU reference using the row-magnitude bound above. All 16 rows in the commit `207ca26` CSV files report `correctness_passed=1`. For BCSSTK14 FP32, the largest absolute difference is 1536 for thread-per-row; the corresponding `max_rel_error` is 2.84627e-07. That relative value is the absolute difference divided by the row magnitude `sum_k |A_ik * x_k|`, which is large for this matrix. Absolute error alone is therefore not a useful pass/fail test for BCSSTK14.

### Limitations

These measurements cover two matrices, one serial CPU reference and one GPU. They do not establish performance on other sparsity patterns, multi-GPU systems or later CUDA toolkits. The CPU figures are serial reference timings. Kernel timings exclude transfers and setup. Per-call and one-shot times include host-side synchronization and are the relevant figures for a single SpMV or a cold start. CPU kernel speedups mix a host CPU clock with GPU CUDA-event times. Resident, per-call and one-shot comparisons use host clocks on both sides.

BCSSTK14 is redistributed from the NIST Matrix Market archive of the Harwell-Boeing collection. See [data/matrices/README.md](data/matrices/README.md) for the source URL and citation.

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

A Matrix Market file can be passed with `--matrix path/to/matrix.mtx`. BCSSTK14 can be selected with `--bcsstk14` when `data/matrices/bcsstk14.mtx` is present.

```bash
./build/cpp/spmv_benchmark --bcsstk14 --precision both --impl all --csv results/spmv/bcsstk14.csv
```

### GPU tests, sanitizer and Slurm

GitHub-hosted CI builds and runs the CPU C++ tests only. GPU validation is local or on a cluster:

```bash
./build/cpp/sparse_gpu_tests
compute-sanitizer --tool memcheck ./build/cpp/sparse_gpu_tests
bash scripts/run_compute_sanitizer.sh
```

`scripts/slurm_gpu_benchmark.sbatch` is a portable Slurm template. The job requires `nvidia-smi`, a visible NVIDIA GPU and a CUDA-enabled build. GPU tests that skip because CUDA or a GPU is missing fail the job. Pass the partition, GPU resource and time limit at submit time, and set `CUDA_MODULE` and `OUTPUT_DIR` for the target cluster.

```bash
export CUDA_MODULE=cuda
export OUTPUT_DIR="$PWD/results/spmv"
sbatch --partition="$PARTITION" --gres="$GPU_GRES" --time="$TIME_LIMIT" \
       --export=ALL scripts/slurm_gpu_benchmark.sbatch
```

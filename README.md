# SparseSolveBench

[![Numerical Tests](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml/badge.svg)](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml)

SparseSolveBench implements and measures compressed sparse row (CSR) sparse
matrix-vector multiplication and CSR-times-dense SpMM. A small compiler
lowers a typed SpMV DSL to CUDA. Optional TACO and cuTile experiments sit
beside the C++/CUDA library. The repository also contains a Python study of
CG and GMRES on manufactured two-dimensional PDE systems. The compiled
kernels are not a complete GPU solver.

## CSR SpMV

The computational kernel is

\[
y = Ax,
\]

where \(A\) is a sparse matrix stored as CSR arrays `values`, `col_indices`,
and `row_offsets`. Row \(i\) occupies
`[row_offsets[i], row_offsets[i+1])`. Empty rows produce \(y_i = 0\).
Rectangular matrices are supported. Indices are 32-bit. Aliasing of `x` and
`y` is rejected.

## Backends

| Backend | Role |
| --- | --- |
| `cpu_reference` | High-precision correctness reference |
| `cpu_serial_compute` | Serial compute-only CPU SpMV |
| `cpu_openmp_compute` | OpenMP compute-only CPU SpMV |
| `cuda_thread_per_row` | One CUDA thread per row |
| `cuda_warp_per_row` | One warp per row, shuffle reduction |
| `cuda_short_rows` | Four short rows per warp |
| `cuda_generated_lpr8`, `cuda_generated_lpr16` | Generated 8- and 16-lane mappings |
| `cuda_adaptive` | Mapping selected from row-length statistics |
| `cusparse` | cuSPARSE generic-API reference |

## Benchmark protocol

Each timed backend is checked against `cpu_reference` before timing. A failed
check aborts the run. Reported times are medians. The four timing scopes are
different quantities:

- `kernel_event`: CUDA-event time around resident SpMV
- `resident_wall`: host clock around repeated resident SpMV plus synchronization
- `per_call_wall`: H2D(`x`) + SpMV + D2H(`y`), with the matrix resident
- `oneshot_wall`: allocation, upload, optional cuSPARSE setup, and the product

Kernel time is not end-to-end latency. GPU-versus-CPU comparisons use
`cpu_serial_compute` or `cpu_openmp_compute` from the same job.

The frozen cross-architecture suite uses `precision=both`, 4 CPU threads,
warmup 10, repeats 50, one-shot warmup 1, three independent runs, and a
held-out matrix split. Clean-source Clipper jobs 864716, 864717, and 864718
recorded commit `e2d9933` with `git_status=0`.

## Verified results

The table reports held-out FP64 medians of three run medians from those clean
jobs. Custom-kernel values are the fastest measured custom `kernel_event`
median on that GPU and matrix. CPU values are same-job `cpu_serial_compute`
medians. Full tables are in
[reports/cross_architecture_study.md](reports/cross_architecture_study.md).

| GPU | Matrix | Fastest custom kernel | Custom kernel (ms) | cuSPARSE kernel (ms) | Serial CPU (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| Tesla V100S | Poisson n=512 | thread / short / adaptive | 0.0378880 | 0.0399200 | 1.3211400 |
| Quadro RTX 8000 | Poisson n=512 | thread-per-row | 0.0509440 | 0.0630080 | 1.4919300 |
| NVIDIA H100 NVL | Poisson n=512 | thread-per-row | 0.0092160 | 0.0206400 | 1.3567400 |
| NVIDIA H100 NVL | skewed 2048 | warp-per-row | 0.0060480 | 0.0127840 | 0.0094310 |

On the same H100 skewed FP64 case, cuSPARSE `per_call_wall` was 0.0350635 ms
and the serial CPU median was 0.0094310 ms. One-shot GPU times were slower
than same-job serial CPU on all 63 held-out FP64 run-cases. Earlier jobs
864625, 864626, and 864627 recorded commit `de7bc6b` on a dirty worktree and
remain archived separately. Historical RTX 8000 tables from commit `207ca26`
are in [Recorded results](#recorded-results). A100 / SM80 is optional and
unmeasured. cuSPARSE racecheck failures are a separate finding; see
[Compute Sanitizer](#compute-sanitizer).

## Quick start

CPU build, tests, and a short benchmark:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cpp/spmv_benchmark --poisson 64 --precision fp64 --impl cpu_serial_compute --csv results/spmv/cpu_smoke.csv
```

CUDA builds need the CUDA toolkit, including cuSPARSE. See
[Quick start CUDA](#quick-start-cuda).

## Architecture

| Component | Role |
| --- | --- |
| `cpp/include/sparse/csr_matrix.hpp` | CSR storage, validation, duplicate summation |
| `cpp/include/sparse/cpu_spmv.hpp` | High-precision correctness reference |
| `cpp/include/sparse/cpu_compute.hpp` | Serial and OpenMP compute-only SpMV |
| `cpp/cuda/src/cuda_spmv.cu` | Thread-per-row, warp-per-row, short-row, generated, and adaptive launches |
| `cpp/cuda/src/cusparse_spmv.cu` | cuSPARSE generic-API reference |
| `scripts/generate_spmv_kernels.py` | Deterministic generator for 8- and 16-lane kernels |
| `cpp/bench/spmv_benchmark.cpp` | Timed benchmark with a metadata sidecar |

Aliasing of `x` and `y` is unsupported. CSR indices are 32-bit. Unknown backend
names are rejected.

## Quick start CPU

Requires CMake 3.20+ and a C++17 compiler. OpenMP is optional.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cpp/sparse_cpu_tests
./build/cpp/spmv_benchmark --bcsstk14 --precision fp64 --impl all --csv results/spmv/bcsstk14_cpu.csv
```

Windows CPU-only with MinGW and Ninja:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=OFF
cmake --build build
ctest --test-dir build --output-on-failure
.\build\cpp\sparse_cpu_tests.exe
.\build\cpp\spmv_benchmark.exe --poisson 64 --precision fp64 --impl cpu_serial_compute --csv results\spmv\spmv_cpu.csv
```

`--impl cpu` remains accepted and maps to `cpu_reference`.

## Quick start CUDA

CUDA builds need the CUDA toolkit, including cuSPARSE. On Windows, CUDA
compilation requires the MSVC toolchain.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;90"
cmake --build build --parallel
./build/cpp/sparse_gpu_tests
./build/cpp/spmv_benchmark --bcsstk14 --precision both --impl all --csv results/spmv/bcsstk14.csv
```

`CMAKE_CUDA_ARCHITECTURES` is configurable. The default CUDA fat binary is
`75;90` for Quadro RTX 8000 and H100 NVL. Use a single native architecture
when measuring one GPU: `75` on RTX 8000, `90` on H100 NVL, and `70` on
Tesla V100S. Enable optional SM70 with `-DSPARSE_ENABLE_SM70=ON` or
`-DCMAKE_CUDA_ARCHITECTURES=70`. SM70 requires a CUDA 12.x toolkit; CUDA 13.0
removed Volta offline compilation. Optional A100 support is
`-DSPARSE_ENABLE_SM80=ON` or `-DCMAKE_CUDA_ARCHITECTURES=80`. The compiled
list is recorded in the benchmark sidecar as `cuda_architectures`.

```bash
bash scripts/check_cuda_architectures.sh
cmake -S . -B build-v100s -DCMAKE_BUILD_TYPE=Release \
  -DSPARSE_ENABLE_SM70=ON -DCMAKE_CUDA_ARCHITECTURES=70
```

GitHub-hosted CI does not run GPU tests. GPU validation is local or on a
cluster. See [Clipper validation](reports/clipper_validation.md).

Additional matrices can be downloaded without committing the files:

```bash
python scripts/download_matrices.py --dest data/matrices
./build/cpp/spmv_benchmark --matrix data/matrices/west0479.mtx --precision fp64 --impl all --csv results/spmv/west0479.csv
```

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

## Cross-architecture study

The suite in [data/experiments/cross_arch_suite.json](data/experiments/cross_arch_suite.json)
keeps tuning and held-out cases separate:

- Tuning: BCSSTK14, Poisson n=256, and one irregular random matrix.
- Held-out: Poisson n=512, additional random seeds, a skewed row distribution,
  a long-row matrix, and optional public matrices `nos5`, `west0479`, `ash219`,
  `bcsstk13`, `gemat11`, and `bcsstk17`.

Adaptive dispatch still uses the mapping-based thresholds. Those thresholds
were not fitted on the evaluation matrices. After a measured run, analysis
reports adaptive regret as the adaptive kernel median divided by the fastest
measured custom kernel on the same run. It also lists cases where cuSPARSE has
the strictly smallest kernel median.

Independent repeats use distinct run IDs. Architecture-specific output stays
under `results/spmv/cross_arch/<gpu-label>/`. Analysis refuses a cross-GPU
comparison until at least two measured GPU identities are present.

```bash
python scripts/download_matrices.py --dest data/matrices
python scripts/run_cross_arch_suite.py --benchmark ./build/cpp/spmv_benchmark \
  --output-dir results/spmv/cross_arch/local --gpu-label local --runs 3
python scripts/analyze_cross_arch.py --input results/spmv/cross_arch/local \
  --output-dir results/spmv/cross_arch/local/analysis
```

The frozen suite uses the same seeds, `precision=both`, 4 CPU threads, warmup
10, repeats 50, three independent runs, and the four timing scopes on every
device. Submit one GPU per job with `sbatch`. Do not start a nested `srun`
inside an existing GPU allocation or interactive GPU step.

Submit from a clean checkout. Keep the build, results, and Slurm stdout
outside the Git worktree so `git_status` can record a clean source tree.
Replace `SCRATCH` with a directory that is not inside the clone. Do not point
`OUTPUT_DIR` at archived jobs 864625, 864626, or 864627.

```bash
git status --porcelain   # must print nothing
export CUDA_MODULE=cuda/12.9
export GCC_MODULE=gcc/13.3.0
export CMAKE_MODULE=cmake/3.28.3
export SCRATCH="$HOME/spmv-clean-rerun"
mkdir -p "$SCRATCH"

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-xarch-rtx8000-%j.out" \
  --export=ALL,GPU_LABEL=rtx8000,CUDA_ARCHITECTURES=75,THREADS=4,BUILD_DIR="$SCRATCH/build-rtx8000",OUTPUT_DIR="$SCRATCH/rtx8000" \
  scripts/slurm_cross_arch_spmv.sbatch

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-xarch-h100-%j.out" \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,THREADS=4,BUILD_DIR="$SCRATCH/build-h100",OUTPUT_DIR="$SCRATCH/h100" \
  scripts/slurm_cross_arch_spmv.sbatch

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:tesla_v100s:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-xarch-v100s-%j.out" \
  --export=ALL,GPU_LABEL=v100s,CUDA_ARCHITECTURES=70,THREADS=4,BUILD_DIR="$SCRATCH/build-v100s",OUTPUT_DIR="$SCRATCH/v100s" \
  scripts/slurm_cross_arch_spmv.sbatch
```

The Slurm script honors `BUILD_DIR` and `OUTPUT_DIR` for the CMake tree, test
logs, CSVs, sidecars, manifests, environment metadata, and analysis files.
`sbatch --output` keeps Slurm stdout outside the worktree. Default in-tree
paths remain available, but a clean-source rerun should not use them.

A100 SM80 support remains optional and is unused on Clipper, which does not
list an A100 GRES. Clean-source jobs 864716, 864717, and 864718 are imported
under `results/spmv/cross_arch_clean_e2d9933/`. Jobs 864625, 864626, and
864627 recorded commit `de7bc6b` on a dirty worktree. Those archived
directories stay the historical record and must not be relabeled as clean-source measurements. Do not copy over
`results/spmv/cross_arch/rtx8000/20261222T053524Z_864625/`,
`results/spmv/cross_arch/h100/20261222T053523Z_864626/`, or
`results/spmv/cross_arch/v100s/20261222T053524Z_864627/`.

## Compute Sanitizer

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --parallel
bash scripts/run_compute_sanitizer.sh
```

The sanitizer script runs GPU correctness tests under memcheck and racecheck,
then short Poisson, skewed, and long-row benchmarks under memcheck. It requires
a CUDA-enabled build, `compute-sanitizer` on `PATH`, and a visible NVIDIA GPU.
A skipped GPU test is treated as a failure. Raw sanitizer logs are kept, and
racecheck error/warning counts are written next to those logs.

GPU tests accept `--backends all|custom|cusparse`. The default remains the full
suite. Use `--backends custom` or `--backends cusparse` to racecheck one group
at a time. Clipper commands for split racecheck on RTX 8000, H100 NVL, and
Tesla V100S are in [reports/clipper_validation.md](reports/clipper_validation.md).

Compute Sanitizer racecheck primarily detects shared-memory hazards. Split
Clipper runs recorded the following results. Custom-kernel racecheck reported
0 hazards and exit code 0 on the RTX 8000, H100 NVL, and Tesla V100S.
cuSPARSE racecheck failed on all three GPUs: the RTX 8000 reported 14 hazards,
13 errors, 1 warning, and exit code 1, with race reports naming
`cusparse::csrmv_v3_kernel`; H100 NVL and Tesla V100S each reported 3 warnings
and exit code 1. The RTX cuSPARSE numerical tests still passed with 42 checks
and 0 failures. Those cuSPARSE findings are recorded as reported and are not
labeled false positives. Failed racecheck jobs keep their original nonzero
exit codes. A minimal cuSPARSE-only reproducer is listed in
[reports/racecheck_investigation.md](reports/racecheck_investigation.md).

## Recorded results

The tables below use the median times in
[results/spmv/rtx8000_207ca26/bcsstk14.csv](results/spmv/rtx8000_207ca26/bcsstk14.csv)
and
[results/spmv/rtx8000_207ca26/poisson256.csv](results/spmv/rtx8000_207ca26/poisson256.csv).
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
[bcsstk14_timed_v2.csv](results/spmv/bcsstk14_timed_v2.csv) and
[poisson256_timed_v2.csv](results/spmv/poisson256_timed_v2.csv).

Clean-source Clipper jobs 864716, 864717, and 864718 recorded V100S, RTX 8000,
and H100 NVL timings for commit `e2d9933`. The aggregated clean tables
are in
[results/spmv/cross_arch_clean_review/timing_summary.csv](results/spmv/cross_arch_clean_review/timing_summary.csv).
Jobs 864625, 864626, and 864627 remain dirty-worktree measurements under
`results/spmv/cross_arch/`. A100 measurement remains pending and is optional.
The historical `207ca26` tables above are unchanged.

## Profiling workflow

```bash
bash scripts/profile_nsight.sh --mode check --output-dir results/spmv/nsight_check
bash scripts/profile_nsight.sh --mode metrics --output-dir results/spmv/nsight_metrics
```

`scripts/profile_nsight.sh` profiles the SpMV benchmark by default and can
profile SpMM with `--benchmark spmm`. `--mode metrics` writes
`ncu_query_metrics.txt` and does not launch a kernel. `--mode ncu` writes
`ncu_<impl>.ncu-rep`. NVIDIA documents `nvcc -O` as host-code optimization;
device optimization uses `-Xptxas`. See
[reports/compiler_optimization.md](reports/compiler_optimization.md).

Nsight metric names depend on the installed tool and GPU. Query them before
collecting a report. Profiling conclusions are pending until a real report is
collected. See [reports/performance_analysis.md](reports/performance_analysis.md).

## Limitations

- Historical GPU results cover two matrices, one serial CPU reference, and one GPU.
- C++ CUDA compilation and GPU kernel execution were not performed on the
  documentation workstation. The optional cuTile experiment did run on the
  local RTX 3050 Ti. Cluster SpMV results are the archived Clipper jobs.
- Clean-source Clipper jobs 864716, 864717, and 864718 measured SM70, SM75,
  and SM90 from commit `e2d9933`. Earlier jobs 864625, 864626, and 864627
  recorded commit `de7bc6b` on a dirty worktree and remain archived. SM80 /
  A100 remains unmeasured. Optional public matrices were skipped because the
  Matrix Market files were missing.
- Split racecheck results are recorded in the investigation report. The raw
  sanitizer logs remain on Clipper and are not committed here.
- The adaptive dispatch rule is a heuristic and can lose.
- The kernel generator emits only two lane mappings.
- Estimated bandwidth from `scripts/analyze_spmv_results.py` is an algorithmic
  byte model, not measured DRAM traffic.
- 32-bit indices limit the supported matrix size.
- This is a research benchmark, not a production sparse-solver library.

## Reproducibility

Historical CSVs are unchanged. New runs should write to a unique output path.
Matrix provenance, download URLs, and checksums are in
[data/matrices/manifest.json](data/matrices/manifest.json). Structural
statistics are in
[data/matrices/characterization.json](data/matrices/characterization.json).

## Documentation

| Document | Purpose |
| --- | --- |
| [reports/spmv_technical_report.md](reports/spmv_technical_report.md) | CSR SpMV algorithm, mappings, and methodology |
| [reports/cross_architecture_study.md](reports/cross_architecture_study.md) | Clean-source Clipper measurements and provenance |
| [reports/performance_analysis.md](reports/performance_analysis.md) | Performance hypotheses and recorded kernel findings |
| [reports/developer_notes.md](reports/developer_notes.md) | Implementation notes for kernels, timing, and tests |
| [reports/clipper_validation.md](reports/clipper_validation.md) | Cluster build and Slurm commands |
| [reports/racecheck_investigation.md](reports/racecheck_investigation.md) | Recorded Compute Sanitizer racecheck results |
| [reports/technical_report.md](reports/technical_report.md) | Python CG/GMRES solver study |
| [reports/variable_diffusion.md](reports/variable_diffusion.md) | Variable-coefficient diffusion experiment |
| [reports/python_benchmark_audit.md](reports/python_benchmark_audit.md) | Python benchmark verification notes |
| [reports/dsl_compiler.md](reports/dsl_compiler.md) | Sparse DSL, IR, and CUDA lowering |
| [reports/spmm.md](reports/spmm.md) | CSR SpMM APIs, schedules, and timing scopes |
| [reports/compiler_optimization.md](reports/compiler_optimization.md) | Compiler-flag and Nsight methodology |
| [reports/external_compiler.md](reports/external_compiler.md) | Optional TACO integration |
| [reports/cutile_experiment.md](reports/cutile_experiment.md) | Optional cuTile CSR SpMV experiment |
| [reports/compiler_extensions_clipper.md](reports/compiler_extensions_clipper.md) | Clipper commands for the new GPU paths |

## Python PDE experiments

The baseline contains 64 configurations for Poisson and convection–diffusion
problems. A separate variable-coefficient experiment adds 24 configurations.

For variable diffusion on a 96 × 96 interior grid, CG required the following
iterations at a relative tolerance of 1e-10.

| Coefficient parameter c | No preconditioner | Jacobi |
| --- | ---: | ---: |
| 0 | 264 | 264 |
| 9 | 539 | 348 |
| 99 | 678 | 366 |

The coefficient is a(x, y) = 1 + cx. At c = 99, Jacobi reduced the iteration
count by about 46% for this manufactured problem.

![Convection–diffusion convergence](figures/convdiff_convergence.png)

Requires Python 3.10 or later.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell, instead
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.benchmark
python -m src.variable_benchmark
```

Python outputs:

- [Baseline results](results/benchmark_results.csv) and [environment](results/environment.json)
- [Convergence traces](results/convergence_traces.json)
- [Variable-coefficient results](results/variable_diffusion.csv) and [experiment notes](reports/variable_diffusion.md)
- [Technical report](reports/technical_report.md) and [Python benchmark audit](reports/python_benchmark_audit.md)

The Python experiments use structured 2D grids and manufactured solutions. They
do not test nonlinear multiphysics systems.

## Project layout

```text
src/                    Problem builders, solvers and benchmark runners
tests/                  Numerical and regression tests
results/                CSV and JSON outputs
figures/                Generated plots
reports/                Mathematical, SpMV, and validation notes
cpp/                    C++/CUDA CSR library, tests, SpMV and SpMM benchmarks
compiler/               Sparse DSL, IR, validation, and CUDA lowering
examples/dsl/           Textual SpMV DSL examples
integrations/taco/      Optional TACO SpMV runner
experiments/cutile/     Optional cuTile CSR SpMV experiment
data/matrices/          Matrix manifest, characterization, and BCSSTK14
scripts/                Download, generation, profiling, Slurm, sanitizer, suite
data/experiments/       Cross-architecture suite manifest
```

## References

- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
- N. Bell and M. Garland, "Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors," SC '09.
- NVIDIA cuSPARSE documentation: https://docs.nvidia.com/cuda/cusparse/
- NVIDIA CUDA Runtime API: https://docs.nvidia.com/cuda/cuda-runtime-api/
- NVIDIA Nsight Compute CLI: https://docs.nvidia.com/nsight-compute/NsightComputeCli/
- NVIDIA cuSPARSE SpMM: https://docs.nvidia.com/cuda/cusparse/#cusparsespmm
- NVIDIA cuTile Python: https://docs.nvidia.com/cuda/cutile-python/
- TACO: http://tensor-compiler.org/
- R. F. Boisvert, R. Pozo, K. Remington, R. Barrett, and J. J. Dongarra, "Matrix Market: A Web Resource for Test Matrix Collections," 1997.
- T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix Collection," ACM TOMS 38(1), 2011.
- Matrix sources: [data/matrices/README.md](data/matrices/README.md)

Author: Mortadha Ghnimi.

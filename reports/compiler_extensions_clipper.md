# Clipper validation for compiler, SpMM, and optional backends

## Recorded results

Jobs 865929 (H100 NVL), 865930 (Tesla V100S) and 865931 (Quadro RTX 8000) ran
commit `ff3e3938a99217c21c064e238f04187a30fd51a5` from clean clones
(`git_status=0`) with CUDA 12.9.

| Check | H100 NVL | Tesla V100S | Quadro RTX 8000 |
| --- | --- | --- | --- |
| CPU SpMV tests | 141, 0 failures | 141, 0 failures | 141, 0 failures |
| GPU SpMV tests | 198, 0 failures | 198, 0 failures | 198, 0 failures |
| CPU SpMM tests | 124, 0 failures | 124, 0 failures | 124, 0 failures |
| GPU SpMM/DSL tests | 956, 0 failures | 956, 0 failures | 956, 0 failures |
| Custom kernels, memcheck and racecheck | clean | clean | clean |
| cuSPARSE memcheck | 0 errors | 0 errors | 0 errors |
| cuSPARSE racecheck, SpMM/DSL suite | 0 hazards | 5 errors | 5 errors, 1 warning |

The cuSPARSE findings are described in
[racecheck_investigation.md](racecheck_investigation.md). Logs, timing rows and
metadata are in [results/clipper_ff3e393](../results/clipper_ff3e393). In these
jobs the Nsight metric query wrongly reported every metric as missing. That was
a script bug, fixed later (see
[compiler_optimization.md](compiler_optimization.md)); no profile was collected
at `ff3e393` by the job itself.

These commands reuse the existing Clipper account, partition, and GPU GRES.
Re-verify modules before submitting. Do not submit from a dirty worktree if
the measurement must be labeled clean-source. Keep `BUILD_DIR`, `OUTPUT_DIR`,
and Slurm stdout outside the Git worktree. Do not overwrite archived SpMV
jobs or a non-empty `OUTPUT_DIR`.

A100 / SM80 remains optional. Tesla V100S needs CUDA 12.x for SM70. cuTile
does not list compute capability 7.0.

## CUDA DSL SpMV and SpMM tests

```bash
export CUDA_MODULE=cuda/12.9
export GCC_MODULE=gcc/13.3.0
export CMAKE_MODULE=cmake/3.28.3
export SCRATCH="$HOME/spmv-compiler-ext"
mkdir -p "$SCRATCH"

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-ext-rtx8000-%j.out" \
  --export=ALL,GPU_LABEL=rtx8000,CUDA_ARCHITECTURES=75,BUILD_DIR="$SCRATCH/build-rtx8000",OUTPUT_DIR="$SCRATCH/rtx8000" \
  scripts/slurm_compiler_extensions.sbatch

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-ext-h100-%j.out" \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,BUILD_DIR="$SCRATCH/build-h100",OUTPUT_DIR="$SCRATCH/h100" \
  scripts/slurm_compiler_extensions.sbatch

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:tesla_v100s:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-ext-v100s-%j.out" \
  --export=ALL,GPU_LABEL=v100s,CUDA_ARCHITECTURES=70,BUILD_DIR="$SCRATCH/build-v100s",OUTPUT_DIR="$SCRATCH/v100s" \
  scripts/slurm_compiler_extensions.sbatch
```

The job requires a visible GPU and `nvcc`. CMake must record a CUDA compiler;
a CPU-only fallback fails the job. GPU SpMV tests and `sparse_spmm_gpu_tests`
must execute on a real device. A skip with code 77 fails the job. Compute
Sanitizer runs custom and cuSPARSE backends separately. A custom-kernel
sanitizer failure fails the job. cuSPARSE findings stay in separate logs and
are not labeled false positives.

## H100 CUDA build, tests, sanitizer, compiler study, and profiling

Interactive commands. These do not submit a job.

```bash
module load gcc/13.3.0
module load cmake/3.28.3
module load cuda/12.9

cmake -S . -B "$SCRATCH/build-h100" -DCMAKE_BUILD_TYPE=Release \
  -DSPARSE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build "$SCRATCH/build-h100" --parallel

"$SCRATCH/build-h100/cpp/sparse_cpu_tests"
"$SCRATCH/build-h100/cpp/sparse_spmm_tests"
"$SCRATCH/build-h100/cpp/sparse_gpu_tests"
"$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends all
"$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends custom
"$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends cusparse

compute-sanitizer --tool memcheck --error-exitcode 1 \
  "$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends custom
compute-sanitizer --tool racecheck --error-exitcode 1 \
  "$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends custom
compute-sanitizer --tool memcheck --error-exitcode 1 \
  "$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends cusparse
compute-sanitizer --tool racecheck --error-exitcode 1 \
  "$SCRATCH/build-h100/cpp/sparse_spmm_gpu_tests" --backends cusparse

python scripts/query_cuda_compiler_flags.py --output "$SCRATCH/compiler_flags.json"
python scripts/run_compiler_opt_study.py --output-dir "$SCRATCH/compiler_opt" --arch 90 \
  --warmup 5 --repeats 20

bash scripts/profile_nsight.sh --mode metrics --output-dir "$SCRATCH/ncu_metrics"
# writes $SCRATCH/ncu_metrics/ncu_query_metrics.txt
bash scripts/profile_nsight.sh --mode ncu --build-dir "$SCRATCH/build-h100" \
  --poisson 32 --impl cuda_warp_per_row --output-dir "$SCRATCH/ncu_spmv"
# --mode ncu writes ncu_<impl>.ncu-rep, ncu_<impl>.csv and profile_smoke.csv
bash scripts/profile_nsight.sh --benchmark spmm --mode ncu \
  --build-dir "$SCRATCH/build-h100" --poisson 32 --width 32 --impl cuda_warp \
  --output-dir "$SCRATCH/ncu_spmm"
# writes $SCRATCH/ncu_spmm/ncu_cuda_warp.ncu-rep and ncu_cuda_warp.csv
```

Use `CMAKE_CUDA_ARCHITECTURES=75` / `--arch 75` on RTX 8000 and `70` with CUDA
12.x on Tesla V100S after confirming the loaded toolkit supports that
architecture.

## Optional TACO and cuTile

TACO does not require a GPU. Build it on the login node or a CPU allocation.

cuTile requires a supported GPU and driver. Do not assume V100S can run it.
RTX 8000 is compute capability 7.5 and is also outside the documented cuTile
list. H100 is 9.0; confirm the installed cuTile/tileiras version before
claiming support.

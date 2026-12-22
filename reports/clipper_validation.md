# Clipper Validation Guide

This guide is for GVSU Clipper. Re-verify modules, account, partition, and GPU
GRES before submitting.

Observed with `sinfo` on the Clipper login node:

- account / partition used here: `rafiqr` / `short-gpu`
- GRES types: `tesla_v100s`, `quadro_rtx_8000`, `nvidia_h100_nvl`
- `short-gpu` time limit: `4:00:00`
- no A100 GRES was listed

Previously observed modules, which must be re-verified:

- `gcc/13.3.0`, `cuda/12.9`, `cmake/3.28.3`

The current branch is `cross-arch-spmv`. Do not assume it has been merged.

Tesla V100S is compute capability 7.0. Optional SM70 compilation needs a CUDA
12.x toolkit. CUDA 13.0 removed Volta offline compilation. Check the loaded
toolkit with:

```bash
module load cuda/12.9
bash scripts/check_cuda_architectures.sh
```

Use one GPU per job. Submit with `sbatch`. If a GPU allocation or interactive
GPU step is already active, run commands directly on that node. Do not start a
nested `srun` inside an existing GPU step.

The frozen suite uses the same matrices, seeds, `precision=both`, 4 CPU
threads, warmup 10, repeats 50, three independent runs, and the four timing
scopes on every device.

## Exact Slurm commands

Load or export the module names first if the job should load them:

```bash
export CUDA_MODULE=cuda/12.9
export GCC_MODULE=gcc/13.3.0
export CMAKE_MODULE=cmake/3.28.3
```

Quadro RTX 8000, SM75:

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --export=ALL,GPU_LABEL=rtx8000,CUDA_ARCHITECTURES=75,THREADS=4 \
  scripts/slurm_cross_arch_spmv.sbatch
```

H100 NVL, SM90:

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,THREADS=4 \
  scripts/slurm_cross_arch_spmv.sbatch
```

Tesla V100S, SM70, optional compilation:

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:tesla_v100s:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --export=ALL,GPU_LABEL=v100s,CUDA_ARCHITECTURES=70,THREADS=4 \
  scripts/slurm_cross_arch_spmv.sbatch
```

Each job builds for the allocated architecture, runs CPU and GPU correctness
tests, executes the frozen suite, writes per-run CSV and metadata sidecars, and
stores results under `results/spmv/cross_arch/<gpu-label>/`. A skipped GPU test
is a failure.

Do not treat unmeasured V100S, RTX 8000, A100, or H100 jobs as completed
results. A100 SM80 support remains optional and is not requested by the
Clipper commands above.

## Minimal interactive sequence

Use this only to debug. After the allocation exists, do not `srun` again.

### A. SSH login

```bash
ssh <username>@clipper.gvsu.edu
```

### B. Branch and status

```bash
cd ~/SparseSolveBench-NVIDIA   # or the actual clone path
git branch --show-current
git status
git rev-parse HEAD
sinfo -o "%P %G %l %a"
```

### C. Interactive GPU allocation

Request one GPU. These examples match the batch GRES types:

```bash
salloc --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
       --cpus-per-task=4 --time=00:30:00
```

```bash
salloc --account=rafiqr --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
       --cpus-per-task=4 --time=00:30:00
```

```bash
salloc --account=rafiqr --partition=short-gpu --gres=gpu:tesla_v100s:1 \
       --cpus-per-task=4 --time=00:30:00
```

The shell is already on the GPU node after `salloc`. Run the remaining steps
directly. Do not start a nested `srun`.

### D. Load modules

```bash
module load gcc/13.3.0
module load cuda/12.9
module load cmake/3.28.3
```

If those versions are unavailable, load the closest verified replacements and
record the actual names. SM70 builds need a toolkit that still lists
`compute_70`.

### E. Check the GPU and compiler

```bash
nvidia-smi
nvcc --version
bash scripts/check_cuda_architectures.sh
cmake --version
g++ --version
```

Confirm that exactly one GPU is visible and that the name matches the request.

### F. Fresh temporary build

RTX 8000:

```bash
export BUILD_DIR="$PWD/build-clipper-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75
```

H100 NVL:

```bash
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=90
```

Tesla V100S:

```bash
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON \
  -DSPARSE_ENABLE_SM70=ON -DCMAKE_CUDA_ARCHITECTURES=70
```

### G. Compile

```bash
cmake --build "$BUILD_DIR" --parallel
```

### H. CPU and GPU tests

```bash
"$BUILD_DIR/cpp/sparse_cpu_tests"
"$BUILD_DIR/cpp/sparse_gpu_tests"
```

GPU tests that print `SKIPPED` or return 77 are not a pass.

### I. Compute Sanitizer

```bash
BUILD_DIR="$BUILD_DIR" bash scripts/run_compute_sanitizer.sh
```

### J. Small correctness smoke benchmark

```bash
export OUT="$PWD/results/spmv/clipper_smoke_$(git rev-parse --short HEAD)_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
"$BUILD_DIR/cpp/spmv_benchmark" --bcsstk14 --precision both --impl all \
  --warmup 2 --repeats 5 --threads 4 --csv "$OUT/bcsstk14_smoke.csv"
```

### K. Metadata and logs

The benchmark writes `$OUT/bcsstk14_smoke.csv.meta.json`. Keep the test output,
`nvidia-smi`, `nvcc --version`, and the architecture check with that directory.

## Frozen suite inside an existing allocation

After the minimal sequence passes, still without nested `srun`:

```bash
export GPU_LABEL=rtx8000
export CUDA_ARCHITECTURES=75
export THREADS=4
bash scripts/slurm_cross_arch_spmv.sbatch
```

Change `GPU_LABEL` and `CUDA_ARCHITECTURES` to `h100` / `90` or `v100s` / `70`
only when that GPU is the allocated device. Keep each GPU label in its own
output directory. Do not overwrite `results/spmv/rtx8000_207ca26/` or the
historical v2 CSVs.

## Copy results back to Windows

From PowerShell on Windows:

```powershell
scp -r <username>@clipper.gvsu.edu:~/SparseSolveBench-NVIDIA/results/spmv/cross_arch .\results\spmv\
```

Use the actual remote directory name. Do not copy over the historical result
directories.

## Single-matrix Slurm helper

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
  --cpus-per-task=4 --time=04:00:00 --export=ALL \
  scripts/slurm_gpu_benchmark.sbatch
```

## Racecheck by backend group

Each job uses one GPU, runs custom CUDA backends and cuSPARSE as separate
racecheck processes, keeps the raw logs and original exit codes, and writes
hazard/error/warning counts. Do not start a nested `srun` inside an existing
GPU step. Do not suppress hazards. A nonzero sanitizer exit remains a failed
job. See [racecheck_investigation.md](racecheck_investigation.md) for the
recorded split results.

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --export=ALL,GPU_LABEL=rtx8000,CUDA_ARCHITECTURES=75,BACKEND_GROUP=all \
  scripts/slurm_racecheck.sbatch

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,BACKEND_GROUP=all \
  scripts/slurm_racecheck.sbatch

sbatch --account=rafiqr --partition=short-gpu --gres=gpu:tesla_v100s:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --export=ALL,GPU_LABEL=v100s,CUDA_ARCHITECTURES=70,BACKEND_GROUP=all \
  scripts/slurm_racecheck.sbatch
```

To racecheck one backend group only, set `BACKEND_GROUP=custom` or
`BACKEND_GROUP=cusparse`. Logs are written under
`results/spmv/sanitizer/<gpu-label>/`. See
[racecheck_investigation.md](racecheck_investigation.md).

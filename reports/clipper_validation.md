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

Re-verify that the checkout you submit is the revision you intend to measure.
Clean-source jobs 864716, 864717, and 864718 completed the frozen suite on
RTX 8000, H100 NVL, and Tesla V100S from commit `e2d9933`. Earlier jobs
864625, 864626, and 864627 recorded commit `de7bc6b` on a dirty worktree and
remain archived. Those measurements are summarized in
[cross_architecture_study.md](cross_architecture_study.md).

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

A clean-source rerun should start from a checkout whose `git status --porcelain`
is empty. Keep the build directory, result directory, and Slurm stdout outside
the Git worktree. `BUILD_DIR` and `OUTPUT_DIR` are honored for CMake, test logs,
CSVs, sidecars, manifests, environment metadata, and analysis. `sbatch --output`
redirects Slurm stdout. Do not reuse the archived job directories
`results/spmv/cross_arch/rtx8000/20261222T053524Z_864625/`,
`results/spmv/cross_arch/h100/20261222T053523Z_864626/`, or
`results/spmv/cross_arch/v100s/20261222T053524Z_864627/`. Those jobs recorded
commit `de7bc6b` on a dirty worktree and stay that way.

Load or export the module names first if the job should load them:

```bash
git status --porcelain   # must print nothing
export CUDA_MODULE=cuda/12.9
export GCC_MODULE=gcc/13.3.0
export CMAKE_MODULE=cmake/3.28.3
export SCRATCH="$HOME/spmv-clean-rerun"
mkdir -p "$SCRATCH"
```

Quadro RTX 8000, SM75:

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:quadro_rtx_8000:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-xarch-rtx8000-%j.out" \
  --export=ALL,GPU_LABEL=rtx8000,CUDA_ARCHITECTURES=75,THREADS=4,BUILD_DIR="$SCRATCH/build-rtx8000",OUTPUT_DIR="$SCRATCH/rtx8000" \
  scripts/slurm_cross_arch_spmv.sbatch
```

H100 NVL, SM90:

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-xarch-h100-%j.out" \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,THREADS=4,BUILD_DIR="$SCRATCH/build-h100",OUTPUT_DIR="$SCRATCH/h100" \
  scripts/slurm_cross_arch_spmv.sbatch
```

Tesla V100S, SM70, optional compilation:

```bash
sbatch --account=rafiqr --partition=short-gpu --gres=gpu:tesla_v100s:1 \
  --cpus-per-task=4 --time=04:00:00 \
  --output="$SCRATCH/slurm-xarch-v100s-%j.out" \
  --export=ALL,GPU_LABEL=v100s,CUDA_ARCHITECTURES=70,THREADS=4,BUILD_DIR="$SCRATCH/build-v100s",OUTPUT_DIR="$SCRATCH/v100s" \
  scripts/slurm_cross_arch_spmv.sbatch
```

Each job builds for the allocated architecture, runs CPU and GPU correctness
tests, executes the frozen suite, writes per-run CSV and metadata sidecars, and
stores results under `OUTPUT_DIR`. A skipped GPU test is a failure. Default
in-tree paths remain supported, but they are not a clean-source rerun.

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

Keep the build outside the Git worktree:

```bash
export SCRATCH="${SCRATCH:-$HOME/spmv-clean-rerun}"
mkdir -p "$SCRATCH"
export BUILD_DIR="$SCRATCH/build-clipper-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
```

RTX 8000:

```bash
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
export SCRATCH="${SCRATCH:-$HOME/spmv-clean-rerun}"
export OUT="$SCRATCH/clipper_smoke_$(git rev-parse --short HEAD)_$(date -u +%Y%m%dT%H%M%SZ)"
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
export SCRATCH="${SCRATCH:-$HOME/spmv-clean-rerun}"
export GPU_LABEL=rtx8000
export CUDA_ARCHITECTURES=75
export THREADS=4
export BUILD_DIR="$SCRATCH/build-rtx8000"
export OUTPUT_DIR="$SCRATCH/rtx8000"
bash scripts/slurm_cross_arch_spmv.sbatch
```

Change `GPU_LABEL` and `CUDA_ARCHITECTURES` to `h100` / `90` or `v100s` / `70`
only when that GPU is the allocated device. Keep each GPU label in its own
output directory. Do not overwrite `results/spmv/rtx8000_207ca26/`, the
historical v2 CSVs, or archived jobs 864625, 864626, and 864627.

## Copy results back to Windows

Copy a clean rerun into a new local import directory. Do not copy it over the
archived dirty-worktree jobs.

From PowerShell on Windows:

```powershell
New-Item -ItemType Directory -Force -Path .\results\spmv\cross_arch_import | Out-Null
scp -r <username>@clipper.gvsu.edu:$HOME/spmv-clean-rerun/rtx8000 .\results\spmv\cross_arch_import\
scp -r <username>@clipper.gvsu.edu:$HOME/spmv-clean-rerun/h100 .\results\spmv\cross_arch_import\
scp -r <username>@clipper.gvsu.edu:$HOME/spmv-clean-rerun/v100s .\results\spmv\cross_arch_import\
```

If a later import should live under `results/spmv/cross_arch/<gpu>/`, copy each
new job directory to a name that does not already exist. Leave
`20261222T053524Z_864625`, `20261222T053523Z_864626`, and
`20261222T053524Z_864627` unchanged. Do not relabel those archived jobs as
clean-source measurements.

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

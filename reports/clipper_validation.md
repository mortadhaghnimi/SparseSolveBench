# Clipper Validation Guide

This guide is for GVSU Clipper. Do not assume a module, account, or GPU is
available until you check it.

Previously observed settings, which must be re-verified:

- modules: `gcc/13.3.0`, `cuda/12.9`, `cmake/3.28.3`
- GPU: Quadro RTX 8000, compute capability 7.5
- account/partition: `rafiqr` / `short-gpu`

The current local branch is `cross-arch-spmv`. Do not assume it has been merged.

Verify the allocated GPU with `nvidia-smi` and `sinfo`. Previously observed
Clipper GPUs included Quadro RTX 8000 and H100 NVL. Do not assume an A100 is
present. Build with the matching `CMAKE_CUDA_ARCHITECTURES` value: 75 for
RTX 8000, 90 for H100, and 80 only if an A100 is actually allocated.

Replace the placeholders below with verified values.

## Minimal validation sequence

### A. SSH login

```bash
ssh <username>@clipper.gvsu.edu
```

### B. Branch and status

```bash
cd ~/NVDIA-Project   # or the actual clone path
git branch --show-current
git status
git rev-parse HEAD
```

### C. Interactive GPU allocation

```bash
salloc --account=<ACCOUNT> --partition=<PARTITION> --gres=<GPU_GRES> \
       --cpus-per-task=4 --time=00:30:00
```

### D. Load modules

```bash
module load gcc/13.3.0
module load cuda/12.9
module load cmake/3.28.3
```

If those versions are unavailable, load the closest verified replacements and
record the actual names.

### E. Check the GPU and compiler

```bash
nvidia-smi
nvcc --version
cmake --version
g++ --version
```

### F. Fresh temporary build

```bash
export BUILD_DIR="$PWD/build-clipper-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75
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
  --warmup 2 --repeats 5 --csv "$OUT/bcsstk14_smoke.csv"
```

### K. Metadata and logs

The benchmark writes `$OUT/bcsstk14_smoke.csv.meta.json`. Keep the test output,
`nvidia-smi`, and `nvcc --version` with that directory.

## Extended performance sequence

Run this only after the minimal sequence passes. Use a unique output directory.
Do not overwrite `results/spmv/rtx8000_207ca26/` or the historical v2 CSVs.

```bash
export OUT="$PWD/results/spmv/clipper_full_$(git rev-parse --short HEAD)_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"

python scripts/download_matrices.py --dest data/matrices

"$BUILD_DIR/cpp/spmv_benchmark" --bcsstk14 --precision both --impl all \
  --warmup 10 --repeats 50 --csv "$OUT/bcsstk14.csv"
"$BUILD_DIR/cpp/spmv_benchmark" --poisson 256 --precision both --impl all \
  --warmup 10 --repeats 50 --csv "$OUT/poisson256.csv"

for name in nos5 west0479 ash219 bcsstk13 gemat11 bcsstk17; do
  "$BUILD_DIR/cpp/spmv_benchmark" --matrix "data/matrices/${name}.mtx" \
    --precision both --impl all --warmup 10 --repeats 50 \
    --csv "$OUT/${name}.csv"
done
```

The historical one-shot protocol still uses 1 warm-up internally when
`--warmup` is positive, and 50 repeats when `--repeats 50` is requested.

Optional profiling, if Nsight is installed and permitted:

```bash
bash scripts/profile_nsight.sh --build-dir "$BUILD_DIR" --mode check \
  --matrix data/matrices/bcsstk14.mtx --impl cuda_warp_per_row --output-dir "$OUT/nsight_check"
bash scripts/profile_nsight.sh --build-dir "$BUILD_DIR" --mode metrics \
  --matrix data/matrices/bcsstk14.mtx --impl cuda_warp_per_row --output-dir "$OUT/nsight_metrics"
```

If `ncu` or `nsys` is missing or blocked, stop and record that profiling is
unavailable. Do not invent metrics.

## Copy results back to Windows

From PowerShell on Windows:

```powershell
scp -r <username>@clipper.gvsu.edu:~/NVDIA-Project/results/spmv/clipper_full_<commit>_<stamp> .\results\spmv\
```

Use the actual remote directory name. Do not copy over the historical result
directories.

## Slurm batch example

```bash
export CUDA_MODULE=cuda/12.9
export GCC_MODULE=gcc/13.3.0
export CMAKE_MODULE=cmake/3.28.3
sbatch --account=<ACCOUNT> --partition=<PARTITION> --gres=<GPU_GRES> \
       --time=<TIME_LIMIT> --cpus-per-task=4 --export=ALL \
       scripts/slurm_gpu_benchmark.sbatch
```

Cross-architecture suite, after the minimal sequence passes:

```bash
export CUDA_ARCHITECTURES=75
export GPU_LABEL=rtx8000
sbatch --account=<ACCOUNT> --partition=<PARTITION> --gres=<GPU_GRES> \
       --time=<TIME_LIMIT> --cpus-per-task=4 --export=ALL \
       scripts/slurm_cross_arch_spmv.sbatch
```

Repeat on another architecture only after that GPU has been allocated. Keep
each GPU label in its own output directory. Do not treat unmeasured A100 or
H100 jobs as completed results.

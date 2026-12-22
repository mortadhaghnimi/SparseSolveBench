#!/usr/bin/env bash
# Slurm GPU SpMV benchmark. GPU type, time limit, partition, toolkit module and
# output directory are intentionally not hard-coded.
#
# Submit with site-specific resources, for example:
#   export CUDA_MODULE=cuda
#   export OUTPUT_DIR="$PWD/results/spmv"
#   sbatch --partition="$PARTITION" --gres="$GPU_GRES" --time="$TIME_LIMIT" \
#          --export=ALL scripts/slurm_gpu_benchmark.sbatch
#
# GPU_GRES might be "gpu:1" or "gpu:1" plus a site GPU type constraint.
# Do not assume a particular partition or module name.

#SBATCH --job-name=sparse-spmv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-spmv-%j.out

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/results/spmv}"
CUDA_MODULE="${CUDA_MODULE:-}"
MATRIX_PATH="${MATRIX_PATH:-}"
POISSON_N="${POISSON_N:-128}"
PRECISION="${PRECISION:-both}"
WARMUP="${WARMUP:-5}"
REPEATS="${REPEATS:-25}"
IMPL="${IMPL:-all}"

if [[ -n "${CUDA_MODULE}" ]]; then
  if command -v module >/dev/null 2>&1; then
    module load "${CUDA_MODULE}"
  else
    echo "CUDA_MODULE=${CUDA_MODULE} was set, but 'module' is not available." >&2
    exit 1
  fi
fi

require_cuda_gpu() {
  if [[ "${CUDA_VISIBLE_DEVICES+x}" == "x" && -z "${CUDA_VISIBLE_DEVICES}" ]]; then
    echo "CUDA_VISIBLE_DEVICES is set but empty; no GPU is visible." >&2
    exit 1
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi was not found. A CUDA GPU and driver are required." >&2
    exit 1
  fi
  if ! nvidia-smi >/dev/null; then
    echo "nvidia-smi failed. A CUDA GPU and driver are required." >&2
    exit 1
  fi
  local gpu_list
  gpu_list="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
  if [[ -z "${gpu_list}" ]]; then
    echo "nvidia-smi reported no NVIDIA GPU." >&2
    exit 1
  fi
}

require_cuda_gpu

mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

if [[ ! -x "${BUILD_DIR}/cpp/spmv_benchmark" && ! -x "${BUILD_DIR}/cpp/spmv_benchmark.exe" ]]; then
  if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc was not found. Load a CUDA toolkit before GPU validation." >&2
    exit 1
  fi
  cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON
  cmake --build "${BUILD_DIR}" --parallel
fi

BENCH="${BUILD_DIR}/cpp/spmv_benchmark"
if [[ ! -x "${BENCH}" ]]; then
  BENCH="${BUILD_DIR}/cpp/spmv_benchmark.exe"
fi
GPU_TESTS="${BUILD_DIR}/cpp/sparse_gpu_tests"
if [[ ! -x "${GPU_TESTS}" ]]; then
  GPU_TESTS="${BUILD_DIR}/cpp/sparse_gpu_tests.exe"
fi
if [[ ! -x "${BENCH}" || ! -x "${GPU_TESTS}" ]]; then
  echo "CUDA GPU benchmark binaries are missing after the build." >&2
  exit 1
fi

if [[ "${IMPL}" == "cpu" ]]; then
  echo "Slurm GPU validation requires a GPU implementation, not --impl cpu." >&2
  exit 1
fi

CSV_PATH="${OUTPUT_DIR}/spmv_benchmark_${SLURM_JOB_ID:-manual}.csv"
ARGS=(--precision "${PRECISION}" --impl "${IMPL}" --warmup "${WARMUP}" --repeats "${REPEATS}" --csv "${CSV_PATH}")
if [[ -n "${MATRIX_PATH}" ]]; then
  ARGS+=(--matrix "${MATRIX_PATH}")
else
  ARGS+=(--poisson "${POISSON_N}")
fi

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
set +e
"${GPU_TESTS}"
gpu_status=$?
set -e
if [[ "${gpu_status}" -eq 77 ]]; then
  echo "GPU tests were skipped because CUDA or a GPU is unavailable." >&2
  exit 1
fi
if [[ "${gpu_status}" -ne 0 ]]; then
  exit "${gpu_status}"
fi

bench_log="${OUTPUT_DIR}/spmv_benchmark_${SLURM_JOB_ID:-manual}.log"
set +e
"${BENCH}" "${ARGS[@]}" | tee "${bench_log}"
bench_status=${PIPESTATUS[0]}
set -e
if [[ "${bench_status}" -ne 0 ]]; then
  exit "${bench_status}"
fi
if grep -q "CUDA support: not compiled" "${bench_log}"; then
  echo "Benchmark ran as a CPU-only build. CUDA is required for GPU validation." >&2
  exit 1
fi
if grep -q "no CUDA device is available" "${bench_log}"; then
  echo "Benchmark found no CUDA device. GPU validation cannot continue." >&2
  exit 1
fi
echo "Wrote ${CSV_PATH}"

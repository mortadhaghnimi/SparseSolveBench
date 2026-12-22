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

mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

if [[ ! -x "${BUILD_DIR}/cpp/spmv_benchmark" && ! -x "${BUILD_DIR}/cpp/spmv_benchmark.exe" ]]; then
  cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD_DIR}" --parallel
fi

BENCH="${BUILD_DIR}/cpp/spmv_benchmark"
if [[ ! -x "${BENCH}" ]]; then
  BENCH="${BUILD_DIR}/cpp/spmv_benchmark.exe"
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
nvidia-smi || true
"${BUILD_DIR}/cpp/sparse_gpu_tests" || {
  status=$?
  if [[ "${status}" -eq 77 ]]; then
    echo "GPU tests skipped."
  else
    exit "${status}"
  fi
}
"${BENCH}" "${ARGS[@]}"
echo "Wrote ${CSV_PATH}"

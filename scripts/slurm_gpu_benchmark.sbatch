#!/usr/bin/env bash
# Slurm GPU SpMV validation and benchmark. Site-specific account, partition,
# GPU type and module names are intentionally not hard-coded.
#
# Submit with placeholders, for example:
#   export CUDA_MODULE=cuda
#   export GCC_MODULE=gcc
#   export CMAKE_MODULE=cmake
#   sbatch --account="$ACCOUNT" --partition="$PARTITION" --gres="$GPU_GRES" \
#          --time="$TIME_LIMIT" --cpus-per-task="$CPUS" --export=ALL \
#          scripts/slurm_gpu_benchmark.sbatch
#
# GPU_GRES might be "gpu:1" or a site-specific GPU constraint.

#SBATCH --job-name=sparse-spmv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-spmv-%j.out

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-slurm-${SLURM_JOB_ID:-manual}}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/results/spmv/slurm_${STAMP}_${SLURM_JOB_ID:-manual}}"
CUDA_MODULE="${CUDA_MODULE:-}"
GCC_MODULE="${GCC_MODULE:-}"
CMAKE_MODULE="${CMAKE_MODULE:-}"
MATRIX_PATH="${MATRIX_PATH:-}"
POISSON_N="${POISSON_N:-128}"
PRECISION="${PRECISION:-both}"
WARMUP="${WARMUP:-5}"
REPEATS="${REPEATS:-25}"
IMPL="${IMPL:-all}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75;80;90}"
RUN_ID="${RUN_ID:-slurm_${SLURM_JOB_ID:-manual}_${STAMP}}"

load_module() {
  local name="$1"
  if [[ -z "${name}" ]]; then
    return 0
  fi
  if command -v module >/dev/null 2>&1; then
    module load "${name}"
  else
    echo "Module ${name} was requested, but 'module' is not available." >&2
    exit 1
  fi
}

load_module "${GCC_MODULE}"
load_module "${CMAKE_MODULE}"
load_module "${CUDA_MODULE}"

if [[ -n "${SLURM_CPUS_PER_TASK:-}" && -z "${OMP_NUM_THREADS:-}" ]]; then
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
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

if [[ "${IMPL}" == "cpu" || "${IMPL}" == "cpu_reference" ]]; then
  echo "Slurm GPU validation requires a GPU implementation, not a CPU-only --impl." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

{
  echo "timestamp_utc=${STAMP}"
  echo "host=$(hostname)"
  echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status=$(git status --porcelain 2>/dev/null | wc -l)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
  echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"
  nvidia-smi
  command -v nvcc >/dev/null 2>&1 && nvcc --version || echo "nvcc missing"
  command -v cmake >/dev/null 2>&1 && cmake --version | head -n 1 || echo "cmake missing"
  command -v g++ >/dev/null 2>&1 && g++ --version | head -n 1 || echo "g++ missing"
} | tee "${OUTPUT_DIR}/environment.txt"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Load a CUDA toolkit before GPU validation." >&2
  exit 1
fi

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
  -DSPARSE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}"
cmake --build "${BUILD_DIR}" --parallel

BENCH="${BUILD_DIR}/cpp/spmv_benchmark"
GPU_TESTS="${BUILD_DIR}/cpp/sparse_gpu_tests"
CPU_TESTS="${BUILD_DIR}/cpp/sparse_cpu_tests"
if [[ ! -x "${BENCH}" || ! -x "${GPU_TESTS}" || ! -x "${CPU_TESTS}" ]]; then
  echo "CUDA GPU benchmark binaries are missing after the build." >&2
  exit 1
fi

set +e
"${CPU_TESTS}" | tee "${OUTPUT_DIR}/cpu_tests.log"
cpu_status=${PIPESTATUS[0]}
set -e
if [[ "${cpu_status}" -ne 0 ]]; then
  exit "${cpu_status}"
fi

set +e
"${GPU_TESTS}" | tee "${OUTPUT_DIR}/gpu_tests.log"
gpu_status=${PIPESTATUS[0]}
set -e
if [[ "${gpu_status}" -eq 77 ]]; then
  echo "GPU tests were skipped because CUDA or a GPU is unavailable." >&2
  exit 1
fi
if [[ "${gpu_status}" -ne 0 ]]; then
  exit "${gpu_status}"
fi
if grep -q "SKIPPED" "${OUTPUT_DIR}/gpu_tests.log"; then
  echo "GPU tests reported SKIPPED. A skipped GPU test is not a pass." >&2
  exit 1
fi

CSV_PATH="${OUTPUT_DIR}/spmv_benchmark.csv"
ARGS=(--precision "${PRECISION}" --impl "${IMPL}" --warmup "${WARMUP}" --repeats "${REPEATS}" --threads "${THREADS}" --run-id "${RUN_ID}" --csv "${CSV_PATH}")
if [[ -n "${MATRIX_PATH}" ]]; then
  ARGS+=(--matrix "${MATRIX_PATH}")
else
  ARGS+=(--poisson "${POISSON_N}")
fi

bench_log="${OUTPUT_DIR}/spmv_benchmark.log"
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
echo "Wrote ${OUTPUT_DIR}"

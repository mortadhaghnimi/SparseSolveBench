#!/usr/bin/env bash
# Cross-architecture GPU SpMV suite. GPU type, account and partition are not
# hard-coded. Pass them on the sbatch command line.
#
# Example:
#   export CUDA_MODULE=cuda
#   export GCC_MODULE=gcc
#   export CMAKE_MODULE=cmake
#   export CUDA_ARCHITECTURES=75
#   export GPU_LABEL=rtx8000
#   sbatch --account="$ACCOUNT" --partition="$PARTITION" --gres="${GPU_GRES:-gpu:1}" \
#          --constraint="$GPU_CONSTRAINT" --time="$TIME_LIMIT" \
#          --cpus-per-task="${CPUS:-4}" --export=ALL \
#          scripts/slurm_cross_arch_spmv.sbatch
#
# Compile targets used by this study:
#   75 = RTX 8000 / Turing, 80 = A100, 90 = H100.
# Build a native SASS image for the allocated GPU with CUDA_ARCHITECTURES.

#SBATCH --job-name=sparse-xarch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-xarch-%j.out

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-xarch-${SLURM_JOB_ID:-manual}}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
GPU_LABEL="${GPU_LABEL:-unspecified}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/results/spmv/cross_arch/${GPU_LABEL}/${STAMP}_${SLURM_JOB_ID:-manual}}"
CUDA_MODULE="${CUDA_MODULE:-}"
GCC_MODULE="${GCC_MODULE:-}"
CMAKE_MODULE="${CMAKE_MODULE:-}"
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75;80;90}"
SUITE_SPLIT="${SUITE_SPLIT:-all}"
INDEPENDENT_RUNS="${INDEPENDENT_RUNS:-3}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
REQUIRE_OPTIONAL="${REQUIRE_OPTIONAL:-0}"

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
mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

{
  echo "timestamp_utc=${STAMP}"
  echo "host=$(hostname)"
  echo "gpu_label=${GPU_LABEL}"
  echo "cuda_architectures=${CUDA_ARCHITECTURES}"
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

if [[ -x "$(command -v python3)" ]]; then
  PYTHON=python3
elif [[ -x "$(command -v python)" ]]; then
  PYTHON=python
else
  echo "Python is required to run the cross-architecture suite." >&2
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

SUITE_ARGS=(
  --benchmark "${BENCH}"
  --output-dir "${OUTPUT_DIR}"
  --gpu-label "${GPU_LABEL}"
  --split "${SUITE_SPLIT}"
  --runs "${INDEPENDENT_RUNS}"
  --threads "${THREADS}"
)
if [[ "${REQUIRE_OPTIONAL}" == "1" ]]; then
  SUITE_ARGS+=(--require-optional)
fi

"${PYTHON}" "${ROOT_DIR}/scripts/run_cross_arch_suite.py" "${SUITE_ARGS[@]}"
"${PYTHON}" "${ROOT_DIR}/scripts/analyze_cross_arch.py" \
  --input "${OUTPUT_DIR}" --output-dir "${OUTPUT_DIR}/analysis"

echo "Wrote ${OUTPUT_DIR}"
echo "Cross-GPU conclusions require measured results from more than one architecture."

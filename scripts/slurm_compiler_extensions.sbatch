#!/usr/bin/env bash
# GPU validation for DSL SpMV kernels and CSR SpMM.
# Submit with sbatch. Do not nest srun.

#SBATCH --job-name=sparse-ext
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-ext-%j.out

set -euo pipefail

absolute_path() {
  local path="$1"
  if [[ "${path}" = /* ]]; then
    printf '%s\n' "${path}"
  else
    printf '%s\n' "$(pwd)/${path}"
  fi
}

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

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
ROOT_DIR="$(cd "${ROOT_DIR}" && pwd)"
GPU_LABEL="${GPU_LABEL:-unspecified}"
BUILD_DIR="$(absolute_path "${BUILD_DIR:-${ROOT_DIR}/build-ext-${SLURM_JOB_ID:-manual}}")"
OUTPUT_DIR="$(absolute_path "${OUTPUT_DIR:-${ROOT_DIR}/results/compiler_ext/${GPU_LABEL}_${SLURM_JOB_ID:-manual}}")"
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75}"

if [[ -n "${CUDA_MODULE:-}" ]] && command -v module >/dev/null 2>&1; then
  module load "${GCC_MODULE:-gcc/13.3.0}"
  module load "${CMAKE_MODULE:-cmake/3.28.3}"
  module load "${CUDA_MODULE}"
fi

require_cuda_gpu

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Load a CUDA toolkit before GPU validation." >&2
  exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake was not found." >&2
  exit 1
fi

if [[ -d "${OUTPUT_DIR}" ]] && [[ -n "$(ls -A "${OUTPUT_DIR}" 2>/dev/null || true)" ]]; then
  echo "Refusing to overwrite existing output directory ${OUTPUT_DIR}" >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"
{
  echo "git_commit=$(git -C "${ROOT_DIR}" rev-parse HEAD)"
  echo "git_status=$(git -C "${ROOT_DIR}" status --porcelain | sed '/^$/d' | wc -l | tr -d ' ')"
  echo "build_dir=${BUILD_DIR}"
  echo "output_dir=${OUTPUT_DIR}"
  echo "cuda_architectures=${CUDA_ARCHITECTURES}"
  nvidia-smi
  nvcc --version
} | tee "${OUTPUT_DIR}/environment.txt"

CMAKE_ARGS=(
  -S "${ROOT_DIR}"
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  -DSPARSE_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}"
)
if [[ "${CUDA_ARCHITECTURES}" == *70* ]]; then
  CMAKE_ARGS+=(-DSPARSE_ENABLE_SM70=ON)
fi
cmake "${CMAKE_ARGS[@]}" | tee "${OUTPUT_DIR}/cmake_configure.log"
cuda_compiler="$(grep "^CMAKE_CUDA_COMPILER:" "${BUILD_DIR}/CMakeCache.txt" | cut -d= -f2- || true)"
if [[ -z "${cuda_compiler}" || "${cuda_compiler}" == *NOTFOUND* ]]; then
  echo "CUDA compiler was not recorded in CMakeCache.txt. CPU-only fallback is not accepted." >&2
  exit 1
fi
if grep -q "CUDA compiler not found" "${OUTPUT_DIR}/cmake_configure.log"; then
  echo "CMake fell back to a CPU-only build. GPU validation requires CUDA." >&2
  exit 1
fi
cmake --build "${BUILD_DIR}" --parallel | tee "${OUTPUT_DIR}/cmake_build.log"

for binary in sparse_cpu_tests sparse_gpu_tests sparse_spmm_tests sparse_spmm_gpu_tests spmm_benchmark; do
  if [[ ! -x "${BUILD_DIR}/cpp/${binary}" ]]; then
    echo "Missing CUDA binary ${BUILD_DIR}/cpp/${binary}" >&2
    exit 1
  fi
done

set +e
"${BUILD_DIR}/cpp/sparse_cpu_tests" | tee "${OUTPUT_DIR}/cpu_tests.log"
cpu_status=${PIPESTATUS[0]}
set -e
if [[ "${cpu_status}" -ne 0 ]]; then
  exit "${cpu_status}"
fi

set +e
"${BUILD_DIR}/cpp/sparse_gpu_tests" | tee "${OUTPUT_DIR}/gpu_tests.log"
gpu_status=${PIPESTATUS[0]}
set -e
if [[ "${gpu_status}" -eq 77 ]] || grep -q "SKIPPED" "${OUTPUT_DIR}/gpu_tests.log"; then
  echo "GPU tests were skipped. A skipped GPU test is not a successful GPU-validation job." >&2
  exit 1
fi
if [[ "${gpu_status}" -ne 0 ]]; then
  exit "${gpu_status}"
fi

set +e
"${BUILD_DIR}/cpp/sparse_spmm_tests" | tee "${OUTPUT_DIR}/spmm_cpu_tests.log"
spmm_cpu_status=${PIPESTATUS[0]}
set -e
if [[ "${spmm_cpu_status}" -ne 0 ]]; then
  exit "${spmm_cpu_status}"
fi

set +e
"${BUILD_DIR}/cpp/sparse_spmm_gpu_tests" --backends all | tee "${OUTPUT_DIR}/spmm_gpu_tests.log"
spmm_gpu_status=${PIPESTATUS[0]}
set -e
if [[ "${spmm_gpu_status}" -eq 77 ]] || grep -q "SKIPPED" "${OUTPUT_DIR}/spmm_gpu_tests.log"; then
  echo "GPU SpMM/DSL tests were skipped. A skipped GPU test is not a successful GPU-validation job." >&2
  exit 1
fi
if [[ "${spmm_gpu_status}" -ne 0 ]]; then
  exit "${spmm_gpu_status}"
fi

"${BUILD_DIR}/cpp/spmm_benchmark" --poisson 32 --width 32 --precision fp64 \
  --impl cuda_thread --warmup 2 --repeats 5 --run-id "${SLURM_JOB_ID:-manual}-thread" \
  --csv "${OUTPUT_DIR}/spmm.csv" | tee "${OUTPUT_DIR}/spmm_thread.log"
"${BUILD_DIR}/cpp/spmm_benchmark" --poisson 32 --width 32 --precision fp64 \
  --impl cuda_warp --warmup 2 --repeats 5 --run-id "${SLURM_JOB_ID:-manual}-warp" \
  --csv "${OUTPUT_DIR}/spmm.csv" | tee "${OUTPUT_DIR}/spmm_warp.log"
"${BUILD_DIR}/cpp/spmm_benchmark" --poisson 32 --width 32 --precision fp64 \
  --impl cusparse --warmup 2 --repeats 5 --run-id "${SLURM_JOB_ID:-manual}-cusparse" \
  --csv "${OUTPUT_DIR}/spmm.csv" | tee "${OUTPUT_DIR}/spmm_cusparse.log"

python3 "${ROOT_DIR}/scripts/query_cuda_compiler_flags.py" \
  --output "${OUTPUT_DIR}/compiler_flags.json"
python3 "${ROOT_DIR}/scripts/run_compiler_opt_study.py" \
  --output-dir "${OUTPUT_DIR}/compiler_opt" --arch "${CUDA_ARCHITECTURES}" \
  --warmup 5 --repeats 20
if command -v ncu >/dev/null 2>&1; then
  python3 "${ROOT_DIR}/scripts/query_ncu_metrics.py" \
    --output "${OUTPUT_DIR}/ncu_metrics.json"
else
  echo "ncu was not found; Nsight metric query was skipped." | tee "${OUTPUT_DIR}/ncu_metrics_skipped.txt"
fi

if ! command -v compute-sanitizer >/dev/null 2>&1; then
  echo "compute-sanitizer was not found. GPU sanitizer validation cannot run." >&2
  exit 1
fi

BUILD_DIR="${BUILD_DIR}" LOG_DIR="${OUTPUT_DIR}/sanitizer_spmv" BACKEND_GROUP=custom \
  bash "${ROOT_DIR}/scripts/run_compute_sanitizer.sh" | tee "${OUTPUT_DIR}/sanitizer_spmv.log"
BUILD_DIR="${BUILD_DIR}" LOG_DIR="${OUTPUT_DIR}/sanitizer_spmm" \
  bash "${ROOT_DIR}/scripts/run_spmm_sanitizer.sh" | tee "${OUTPUT_DIR}/sanitizer_spmm.log"

echo "Wrote ${OUTPUT_DIR}"

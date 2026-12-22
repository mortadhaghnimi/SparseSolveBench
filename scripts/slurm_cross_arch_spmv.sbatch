#!/usr/bin/env bash
# Cross-architecture GPU SpMV suite.
# Submit with sbatch. Do not wrap this script in srun, and do not launch a
# nested srun from an existing GPU allocation or interactive GPU step.
#
# Clipper examples are in reports/clipper_validation.md.
# One GPU per job:
#   tesla_v100s      -> GPU_LABEL=v100s   CUDA_ARCHITECTURES=70
#   quadro_rtx_8000  -> GPU_LABEL=rtx8000 CUDA_ARCHITECTURES=75
#   nvidia_h100_nvl  -> GPU_LABEL=h100    CUDA_ARCHITECTURES=90
# A100 / SM80 is optional and is not a Clipper GRES.

#SBATCH --job-name=sparse-xarch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-xarch-%j.out

set -euo pipefail

absolute_path() {
  local path="$1"
  if [[ "${path}" = /* ]]; then
    printf '%s\n' "${path}"
  else
    printf '%s\n' "$(pwd)/${path}"
  fi
}

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
ROOT_DIR="$(cd "${ROOT_DIR}" && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
GPU_LABEL="${GPU_LABEL:-unspecified}"
BUILD_DIR="$(absolute_path "${BUILD_DIR:-${ROOT_DIR}/build-xarch-${SLURM_JOB_ID:-manual}}")"
OUTPUT_DIR="$(absolute_path "${OUTPUT_DIR:-${ROOT_DIR}/results/spmv/cross_arch/${GPU_LABEL}/${STAMP}_${SLURM_JOB_ID:-manual}}")"
CUDA_MODULE="${CUDA_MODULE:-}"
GCC_MODULE="${GCC_MODULE:-}"
CMAKE_MODULE="${CMAKE_MODULE:-}"
SUITE_SPLIT="${SUITE_SPLIT:-all}"
INDEPENDENT_RUNS="${INDEPENDENT_RUNS:-3}"
THREADS="${THREADS:-4}"
REQUIRE_OPTIONAL="${REQUIRE_OPTIONAL:-0}"
EXPECTED_GPU_NAME="${EXPECTED_GPU_NAME:-}"
EXPECTED_COMPUTE_CAP="${EXPECTED_COMPUTE_CAP:-}"

case "${GPU_LABEL}" in
  v100s)
    CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-70}"
    EXPECTED_GPU_NAME="${EXPECTED_GPU_NAME:-V100}"
    EXPECTED_COMPUTE_CAP="${EXPECTED_COMPUTE_CAP:-7.0}"
    ;;
  rtx8000)
    CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75}"
    EXPECTED_GPU_NAME="${EXPECTED_GPU_NAME:-RTX 8000}"
    EXPECTED_COMPUTE_CAP="${EXPECTED_COMPUTE_CAP:-7.5}"
    ;;
  h100)
    CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-90}"
    EXPECTED_GPU_NAME="${EXPECTED_GPU_NAME:-H100}"
    EXPECTED_COMPUTE_CAP="${EXPECTED_COMPUTE_CAP:-9.0}"
    ;;
  a100)
    CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-80}"
    EXPECTED_GPU_NAME="${EXPECTED_GPU_NAME:-A100}"
    EXPECTED_COMPUTE_CAP="${EXPECTED_COMPUTE_CAP:-8.0}"
    ;;
  *)
    CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75;90}"
    ;;
esac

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

export OMP_NUM_THREADS="${THREADS}"

if [[ -n "${SLURM_STEP_ID:-}" && "${SLURM_STEP_ID}" != "batch" ]]; then
  echo "Already inside Slurm step ${SLURM_STEP_ID}; running the suite directly."
  echo "Do not start another srun from this GPU step."
fi

require_one_cuda_gpu() {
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
  local gpu_count
  gpu_count="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${gpu_count}" != "1" ]]; then
    echo "This study requires exactly one visible GPU, found ${gpu_count}." >&2
    nvidia-smi --query-gpu=index,name,compute_cap --format=csv >&2 || true
    exit 1
  fi
  local gpu_name gpu_cc
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  gpu_cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
  if [[ -n "${EXPECTED_GPU_NAME}" && "${gpu_name}" != *"${EXPECTED_GPU_NAME}"* ]]; then
    echo "Allocated GPU '${gpu_name}' does not match expected name fragment '${EXPECTED_GPU_NAME}'." >&2
    exit 1
  fi
  if [[ -n "${EXPECTED_COMPUTE_CAP}" && "${gpu_cc}" != "${EXPECTED_COMPUTE_CAP}" ]]; then
    echo "Allocated GPU compute capability '${gpu_cc}' does not match '${EXPECTED_COMPUTE_CAP}'." >&2
    exit 1
  fi
}

require_one_cuda_gpu
cd "${ROOT_DIR}"

# Capture source-tree status before creating build or result directories.
GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_STATUS_PORCELAIN="$(git status --porcelain 2>/dev/null || true)"
GIT_STATUS_COUNT="$(printf '%s\n' "${GIT_STATUS_PORCELAIN}" | sed '/^$/d' | wc -l | tr -d ' ')"

refuse_protected_output() {
  local protected
  for protected in \
    "${ROOT_DIR}/results/spmv/cross_arch/rtx8000/20261222T053524Z_864625" \
    "${ROOT_DIR}/results/spmv/cross_arch/h100/20261222T053523Z_864626" \
    "${ROOT_DIR}/results/spmv/cross_arch/v100s/20261222T053524Z_864627"
  do
    case "${OUTPUT_DIR}" in
      "${protected}"|"${protected}/"*)
        echo "OUTPUT_DIR ${OUTPUT_DIR} would overwrite archived job results in ${protected}." >&2
        echo "Archived jobs 864625, 864626, and 864627 remain dirty-worktree measurements." >&2
        exit 1
        ;;
    esac
  done
}

refuse_protected_output
if [[ -f "${OUTPUT_DIR}/run_manifest.json" ]]; then
  echo "OUTPUT_DIR ${OUTPUT_DIR} already contains run_manifest.json; refusing to overwrite." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}"

{
  echo "timestamp_utc=${STAMP}"
  echo "host=$(hostname)"
  echo "gpu_label=${GPU_LABEL}"
  echo "cuda_architectures=${CUDA_ARCHITECTURES}"
  echo "cpu_threads=${THREADS}"
  echo "independent_runs=${INDEPENDENT_RUNS}"
  echo "root_dir=${ROOT_DIR}"
  echo "build_dir=${BUILD_DIR}"
  echo "output_dir=${OUTPUT_DIR}"
  echo "git_commit=${GIT_COMMIT}"
  echo "git_status=${GIT_STATUS_COUNT}"
  if [[ -n "${GIT_STATUS_PORCELAIN}" ]]; then
    printf '%s\n' "${GIT_STATUS_PORCELAIN}" | sed 's/^/git_porcelain=/'
  fi
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
  echo "SLURM_STEP_ID=${SLURM_STEP_ID:-unset}"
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

bash "${ROOT_DIR}/scripts/check_cuda_architectures.sh" | tee "${OUTPUT_DIR}/cuda_architectures.txt"
if [[ "${CUDA_ARCHITECTURES}" == *70* ]]; then
  if ! nvcc --list-gpu-arch | grep -qx "compute_70"; then
    echo "SM70 was requested, but this CUDA toolkit cannot compile compute_70." >&2
    echo "Tesla V100S builds need CUDA 12.x." >&2
    exit 1
  fi
fi

if [[ -x "$(command -v python3)" ]]; then
  PYTHON=python3
elif [[ -x "$(command -v python)" ]]; then
  PYTHON=python
else
  echo "Python is required to run the cross-architecture suite." >&2
  exit 1
fi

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
if [[ "${CUDA_ARCHITECTURES}" == *80* ]]; then
  CMAKE_ARGS+=(-DSPARSE_ENABLE_SM80=ON)
fi

cmake "${CMAKE_ARGS[@]}"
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

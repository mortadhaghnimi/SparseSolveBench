#!/usr/bin/env bash
# Racecheck one GPU with custom CUDA backends and cuSPARSE in separate runs.
# Submit with sbatch. Do not wrap this script in srun, and do not launch a
# nested srun from an existing GPU allocation.
#
# BACKEND_GROUP=all runs both groups separately and keeps both raw logs.
# BACKEND_GROUP=custom or cusparse runs only that group.

#SBATCH --job-name=sparse-race
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-race-%j.out

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-race-${SLURM_JOB_ID:-manual}}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
GPU_LABEL="${GPU_LABEL:-unspecified}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/results/spmv/sanitizer/${GPU_LABEL}/${STAMP}_${SLURM_JOB_ID:-manual}}"
CUDA_MODULE="${CUDA_MODULE:-}"
GCC_MODULE="${GCC_MODULE:-}"
CMAKE_MODULE="${CMAKE_MODULE:-}"
BACKEND_GROUP="${BACKEND_GROUP:-all}"
SANITIZER="${COMPUTE_SANITIZER:-compute-sanitizer}"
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

if [[ -n "${SLURM_STEP_ID:-}" && "${SLURM_STEP_ID}" != "batch" ]]; then
  echo "Already inside Slurm step ${SLURM_STEP_ID}; running racecheck directly."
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
  local gpu_count
  gpu_count="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${gpu_count}" != "1" ]]; then
    echo "Racecheck requires exactly one visible GPU, found ${gpu_count}." >&2
    exit 1
  fi
  local gpu_name gpu_cc
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  gpu_cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
  if [[ -n "${EXPECTED_GPU_NAME}" && "${gpu_name}" != *"${EXPECTED_GPU_NAME}"* ]]; then
    echo "Allocated GPU '${gpu_name}' does not match '${EXPECTED_GPU_NAME}'." >&2
    exit 1
  fi
  if [[ -n "${EXPECTED_COMPUTE_CAP}" && "${gpu_cc}" != "${EXPECTED_COMPUTE_CAP}" ]]; then
    echo "Allocated GPU compute capability '${gpu_cc}' does not match '${EXPECTED_COMPUTE_CAP}'." >&2
    exit 1
  fi
}

require_one_cuda_gpu
mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

{
  echo "timestamp_utc=${STAMP}"
  echo "host=$(hostname)"
  echo "gpu_label=${GPU_LABEL}"
  echo "backend_group=${BACKEND_GROUP}"
  echo "cuda_architectures=${CUDA_ARCHITECTURES}"
  echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
  echo "SLURM_STEP_ID=${SLURM_STEP_ID:-unset}"
  nvidia-smi
  command -v nvcc >/dev/null 2>&1 && nvcc --version || echo "nvcc missing"
  command -v "${SANITIZER}" >/dev/null 2>&1 && "${SANITIZER}" --version || echo "compute-sanitizer missing"
} | tee "${OUTPUT_DIR}/environment.txt"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Load a CUDA toolkit before racecheck." >&2
  exit 1
fi
if ! command -v "${SANITIZER}" >/dev/null 2>&1; then
  echo "compute-sanitizer was not found." >&2
  exit 1
fi

if [[ -x "$(command -v python3)" ]]; then
  PYTHON=python3
elif [[ -x "$(command -v python)" ]]; then
  PYTHON=python
else
  echo "Python is required to summarize racecheck logs." >&2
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
cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --parallel

GPU_TESTS="${BUILD_DIR}/cpp/sparse_gpu_tests"
if [[ ! -x "${GPU_TESTS}" ]]; then
  echo "GPU tests are missing after the build." >&2
  exit 1
fi

set +e
"${GPU_TESTS}" | tee "${OUTPUT_DIR}/gpu_tests_default.log"
default_status=${PIPESTATUS[0]}
set -e
if [[ "${default_status}" -eq 77 ]] || grep -q "SKIPPED" "${OUTPUT_DIR}/gpu_tests_default.log"; then
  echo "GPU tests were skipped. Racecheck requires a CUDA device." >&2
  exit 1
fi
if [[ "${default_status}" -ne 0 ]]; then
  exit "${default_status}"
fi

run_group() {
  local group="$1"
  local log="${OUTPUT_DIR}/${group}_racecheck.log"
  set +e
  "${GPU_TESTS}" --backends "${group}" | tee "${OUTPUT_DIR}/${group}_gpu_tests.log"
  local test_status=${PIPESTATUS[0]}
  set -e
  if [[ "${test_status}" -ne 0 ]]; then
    echo "Correctness tests failed for backend group ${group}." >&2
    return "${test_status}"
  fi
  set +e
  "${SANITIZER}" --tool racecheck --error-exitcode 1 \
    "${GPU_TESTS}" --backends "${group}" >"${log}" 2>&1
  local race_status=$?
  set -e
  echo "${race_status}" >"${OUTPUT_DIR}/${group}_racecheck.exitcode"
  return 0
}

groups=()
case "${BACKEND_GROUP}" in
  all)
    groups=(custom cusparse)
    ;;
  custom|cusparse)
    groups=("${BACKEND_GROUP}")
    ;;
  *)
    echo "BACKEND_GROUP must be all, custom or cusparse." >&2
    exit 1
    ;;
esac

summary_args=()
for group in "${groups[@]}"; do
  run_group "${group}"
  summary_args+=(--log "${OUTPUT_DIR}/${group}_racecheck.log")
  summary_args+=(--exitcode "${OUTPUT_DIR}/${group}_racecheck.exitcode")
done

set +e
"${PYTHON}" "${ROOT_DIR}/scripts/summarize_racecheck.py" \
  "${summary_args[@]}" --output "${OUTPUT_DIR}/racecheck_summary.json" \
  | tee "${OUTPUT_DIR}/racecheck_counts.txt"
summary_status=${PIPESTATUS[0]}
set -e

echo "Wrote raw racecheck logs and counts under ${OUTPUT_DIR}"
echo "Hazards and cuSPARSE warnings are reported as recorded; they are not suppressed."

fail=0
if [[ "${summary_status}" -ne 0 ]]; then
  echo "racecheck summary parser exited ${summary_status}" >&2
  fail=1
fi
for group in "${groups[@]}"; do
  status="$(cat "${OUTPUT_DIR}/${group}_racecheck.exitcode")"
  if [[ "${status}" -ne 0 ]]; then
    echo "racecheck for ${group} exited ${status}" >&2
    fail=1
  fi
done
if grep -Eq '"errors": [1-9]' "${OUTPUT_DIR}/racecheck_summary.json"; then
  echo "racecheck summary recorded one or more errors." >&2
  fail=1
fi
if grep -Eq '"warnings": [1-9]' "${OUTPUT_DIR}/racecheck_summary.json"; then
  echo "racecheck summary recorded one or more warnings; they are not treated as false positives." >&2
fi
exit "${fail}"

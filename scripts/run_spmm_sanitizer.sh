#!/usr/bin/env bash
# Compute Sanitizer for GPU SpMM/DSL tests, split by backend group.
# Custom-kernel failures are fatal. cuSPARSE findings stay separately classified.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
SANITIZER="${COMPUTE_SANITIZER:-compute-sanitizer}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/results/spmm/sanitizer/local_$(date -u +%Y%m%dT%H%M%SZ)}"

if ! command -v "${SANITIZER}" >/dev/null 2>&1; then
  echo "compute-sanitizer was not found. Load a CUDA toolkit module or add it to PATH." >&2
  exit 1
fi

GPU_TESTS="${BUILD_DIR}/cpp/sparse_spmm_gpu_tests"
if [[ ! -x "${GPU_TESTS}" ]]; then
  echo "Missing ${GPU_TESTS}. Build with CUDA enabled first." >&2
  exit 1
fi

set +e
"${GPU_TESTS}" --backends all
gpu_status=$?
set -e
if [[ "${gpu_status}" -eq 77 ]]; then
  echo "GPU SpMM/DSL tests were skipped. Compute Sanitizer validation requires a CUDA device." >&2
  exit 1
fi
if [[ "${gpu_status}" -ne 0 ]]; then
  exit "${gpu_status}"
fi

mkdir -p "${LOG_DIR}"

run_tool() {
  local tool="$1"
  local group="$2"
  local log="${LOG_DIR}/${group}_${tool}.log"
  local exitcode_file="${LOG_DIR}/${group}_${tool}.exitcode"
  # Callers run this under "set +e". Re-enabling errexit here would end the
  # script at the first finding, before status.txt is written.
  "${SANITIZER}" --tool "${tool}" --error-exitcode 1 \
    "${GPU_TESTS}" --backends "${group}" >"${log}" 2>&1
  local status=$?
  echo "${status}" >"${exitcode_file}"
  echo "${group}_${tool}_exit=${status}"
  return "${status}"
}

custom_memcheck=0
custom_racecheck=0
cusparse_memcheck=0
cusparse_racecheck=0

set +e
run_tool memcheck custom
custom_memcheck=$?
run_tool racecheck custom
custom_racecheck=$?
run_tool memcheck cusparse
cusparse_memcheck=$?
run_tool racecheck cusparse
cusparse_racecheck=$?
set -e

{
  echo "custom_memcheck_exit=${custom_memcheck}"
  echo "custom_racecheck_exit=${custom_racecheck}"
  echo "cusparse_memcheck_exit=${cusparse_memcheck}"
  echo "cusparse_racecheck_exit=${cusparse_racecheck}"
} | tee "${LOG_DIR}/status.txt"

if [[ "${custom_memcheck}" -ne 0 || "${custom_racecheck}" -ne 0 ]]; then
  echo "Custom-kernel sanitizer failed. Raw logs are under ${LOG_DIR}." >&2
  exit 1
fi
if [[ "${cusparse_memcheck}" -ne 0 || "${cusparse_racecheck}" -ne 0 ]]; then
  echo "cuSPARSE sanitizer reported findings. Logs are retained and are not treated as a pass or as false positives." >&2
fi

echo "Wrote sanitizer logs under ${LOG_DIR}"

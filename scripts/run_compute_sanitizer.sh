#!/usr/bin/env bash
# Run NVIDIA Compute Sanitizer on the GPU correctness tests and a short benchmark.
# Requires a CUDA-enabled build and a visible NVIDIA GPU.
#
# Local:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --parallel
#   bash scripts/run_compute_sanitizer.sh
#
# HPC: load the site CUDA module first, then run the same commands.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
SANITIZER="${COMPUTE_SANITIZER:-compute-sanitizer}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/results/spmv/sanitizer/local_$(date -u +%Y%m%dT%H%M%SZ)}"
BACKEND_GROUP="${BACKEND_GROUP:-all}"

if ! command -v "${SANITIZER}" >/dev/null 2>&1; then
  echo "compute-sanitizer was not found. Load a CUDA toolkit module or add it to PATH." >&2
  exit 1
fi

GPU_TESTS="${BUILD_DIR}/cpp/sparse_gpu_tests"
BENCH="${BUILD_DIR}/cpp/spmv_benchmark"
if [[ ! -x "${GPU_TESTS}" ]]; then
  echo "Missing ${GPU_TESTS}. Build with CUDA enabled first." >&2
  exit 1
fi

set +e
"${GPU_TESTS}"
gpu_status=$?
set -e
if [[ "${gpu_status}" -eq 77 ]]; then
  echo "GPU tests were skipped. Compute Sanitizer validation requires a CUDA device." >&2
  exit 1
fi
if [[ "${gpu_status}" -ne 0 ]]; then
  exit "${gpu_status}"
fi

mkdir -p "${LOG_DIR}"
set +e
"${SANITIZER}" --tool memcheck --error-exitcode 1 "${GPU_TESTS}" \
  >"${LOG_DIR}/memcheck.log" 2>&1
memcheck_status=$?
set -e
if [[ "${memcheck_status}" -ne 0 ]]; then
  echo "memcheck failed; raw log kept at ${LOG_DIR}/memcheck.log" >&2
  exit "${memcheck_status}"
fi

summarize_log() {
  local log="$1"
  local exitcode_file="$2"
  if command -v python3 >/dev/null 2>&1; then
    python3 "${ROOT_DIR}/scripts/summarize_racecheck.py" \
      --log "${log}" --exitcode "${exitcode_file}" \
      --output "${LOG_DIR}/racecheck_summary.json"
  else
    python "${ROOT_DIR}/scripts/summarize_racecheck.py" \
      --log "${log}" --exitcode "${exitcode_file}" \
      --output "${LOG_DIR}/racecheck_summary.json"
  fi
}

set +e
if [[ "${BACKEND_GROUP}" == "all" ]]; then
  race_log="${LOG_DIR}/racecheck.log"
  "${SANITIZER}" --tool racecheck --error-exitcode 1 "${GPU_TESTS}" \
    >"${race_log}" 2>&1
else
  race_log="${LOG_DIR}/${BACKEND_GROUP}_racecheck.log"
  "${SANITIZER}" --tool racecheck --error-exitcode 1 \
    "${GPU_TESTS}" --backends "${BACKEND_GROUP}" \
    >"${race_log}" 2>&1
fi
race_status=$?
set -e
race_exitcode_file="${race_log%.log}.exitcode"
echo "${race_status}" >"${race_exitcode_file}"
set +e
summarize_log "${race_log}" "${race_exitcode_file}"
summary_status=$?
set -e
echo "Wrote sanitizer logs under ${LOG_DIR}"
if [[ "${race_status}" -ne 0 ]]; then
  echo "racecheck reported a failing status; hazards were not suppressed." >&2
  exit "${race_status}"
fi
if [[ "${summary_status}" -ne 0 ]]; then
  echo "racecheck summary parser exited ${summary_status}; raw log kept at ${race_log}" >&2
  exit "${summary_status}"
fi
"${SANITIZER}" --tool memcheck --error-exitcode 1 \
  "${BENCH}" --poisson 32 --precision fp64 --impl all --warmup 1 --repeats 2 \
  --csv "${ROOT_DIR}/results/spmv/sanitizer_smoke.csv"
"${SANITIZER}" --tool memcheck --error-exitcode 1 \
  "${BENCH}" --skewed 64 64 --skewed-short 4 --skewed-long 32 --skewed-heavy 4 \
  --precision fp64 --impl all --warmup 1 --repeats 2 \
  --csv "${ROOT_DIR}/results/spmv/sanitizer_skewed.csv"
"${SANITIZER}" --tool memcheck --error-exitcode 1 \
  "${BENCH}" --long-rows 32 64 --long-row-nnz 32 --precision fp64 --impl all \
  --warmup 1 --repeats 2 --csv "${ROOT_DIR}/results/spmv/sanitizer_longrows.csv"

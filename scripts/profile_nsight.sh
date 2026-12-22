#!/usr/bin/env bash
# Optional Nsight Compute / Nsight Systems workflow for SpMV.
# This script does not invent metrics. Query the installed tool before collecting.
#
# Example:
#   bash scripts/profile_nsight.sh --build-dir build --matrix data/matrices/bcsstk14.mtx \
#        --impl cuda_warp_per_row --output-dir results/spmv/nsight_manual

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
OUTPUT_DIR=""
MATRIX_PATH=""
POISSON_N=""
IMPL="cuda_warp_per_row"
PRECISION="fp64"
NCU_BIN="${NCU_BIN:-ncu}"
NSYS_BIN="${NSYS_BIN:-nsys}"
MODE="check"

usage() {
  cat <<'EOF'
Usage: bash scripts/profile_nsight.sh [options]
  --build-dir DIR
  --output-dir DIR
  --matrix PATH
  --poisson N
  --impl NAME
  --precision fp32|fp64
  --mode check|metrics|ncu|nsys
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --matrix) MATRIX_PATH="$2"; shift 2 ;;
    --poisson) POISSON_N="$2"; shift 2 ;;
    --impl) IMPL="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${OUTPUT_DIR}" ]]; then
  echo "--output-dir is required and must be unique; historical results are not overwritten." >&2
  exit 1
fi

BENCH="${BUILD_DIR}/cpp/spmv_benchmark"
if [[ ! -x "${BENCH}" ]]; then
  echo "missing ${BENCH}. Build a CUDA-enabled binary first." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "impl=${IMPL}"
  echo "precision=${PRECISION}"
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version --format=csv || echo "nvidia-smi unavailable"
  command -v nvcc >/dev/null 2>&1 && nvcc --version || echo "nvcc unavailable"
  command -v "${NCU_BIN}" >/dev/null 2>&1 && "${NCU_BIN}" --version || echo "ncu unavailable"
  command -v "${NSYS_BIN}" >/dev/null 2>&1 && "${NSYS_BIN}" --version || echo "nsys unavailable"
} | tee "${OUTPUT_DIR}/environment.txt"

BENCH_ARGS=(--precision "${PRECISION}" --impl "${IMPL}" --warmup 2 --repeats 5 --csv "${OUTPUT_DIR}/profile_smoke.csv")
if [[ -n "${MATRIX_PATH}" ]]; then
  BENCH_ARGS+=(--matrix "${MATRIX_PATH}")
elif [[ -n "${POISSON_N}" ]]; then
  BENCH_ARGS+=(--poisson "${POISSON_N}")
else
  echo "provide --matrix PATH or --poisson N" >&2
  exit 1
fi

if [[ "${MODE}" == "check" ]]; then
  echo "Tool availability written to ${OUTPUT_DIR}/environment.txt"
  echo "Profiling remains pending until --mode ncu or --mode nsys is run on a GPU node."
  exit 0
fi

if [[ "${MODE}" == "metrics" ]]; then
  if ! command -v "${NCU_BIN}" >/dev/null 2>&1; then
    echo "ncu was not found. Load Nsight Compute or set NCU_BIN." >&2
    exit 1
  fi
  "${NCU_BIN}" --query-metrics > "${OUTPUT_DIR}/ncu_query_metrics.txt"
  echo "Wrote ${OUTPUT_DIR}/ncu_query_metrics.txt"
  echo "Inspect that file before selecting metric names for this GPU and Nsight version."
  exit 0
fi

if [[ "${MODE}" == "ncu" ]]; then
  if ! command -v "${NCU_BIN}" >/dev/null 2>&1; then
    echo "ncu was not found. Nsight Compute profiling cannot run on this machine." >&2
    exit 1
  fi
  # Metric names vary by GPU and Nsight version. These are requested names, not
  # claims that every name exists. If ncu rejects a metric, rerun --mode metrics.
  METRICS="${NCU_METRICS:-gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem}"
  "${NCU_BIN}" --metrics "${METRICS}" --target-processes all \
    --export "${OUTPUT_DIR}/ncu_${IMPL}" \
    "${BENCH}" "${BENCH_ARGS[@]}"
  echo "Wrote Nsight Compute report under ${OUTPUT_DIR}"
  exit 0
fi

if [[ "${MODE}" == "nsys" ]]; then
  if ! command -v "${NSYS_BIN}" >/dev/null 2>&1; then
    echo "nsys was not found. Nsight Systems profiling cannot run on this machine." >&2
    exit 1
  fi
  "${NSYS_BIN}" profile --trace=cuda,nvtx,osrt --output "${OUTPUT_DIR}/nsys_${IMPL}" \
    "${BENCH}" "${BENCH_ARGS[@]}"
  echo "Wrote Nsight Systems report under ${OUTPUT_DIR}"
  exit 0
fi

echo "unknown --mode ${MODE}" >&2
exit 1

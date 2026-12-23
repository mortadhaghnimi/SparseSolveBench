#!/usr/bin/env bash
# Optional Nsight Compute / Nsight Systems workflow.
# Default target is the SpMV benchmark. Pass --benchmark spmm to profile SpMM.
# This script does not invent metrics. Query the installed tool before collecting.
#
# Metric discovery:
#   bash scripts/profile_nsight.sh --mode metrics --output-dir "$SCRATCH/ncu_metrics"
# SpMV profile:
#   bash scripts/profile_nsight.sh --build-dir "$SCRATCH/build-h100" --mode ncu \
#        --poisson 32 --impl cuda_warp_per_row --output-dir "$SCRATCH/ncu_spmv"
# SpMM profile:
#   bash scripts/profile_nsight.sh --benchmark spmm --build-dir "$SCRATCH/build-h100" \
#        --mode ncu --poisson 32 --width 32 --impl cuda_warp --output-dir "$SCRATCH/ncu_spmm"

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
OUTPUT_DIR=""
MATRIX_PATH=""
POISSON_N=""
BCSSTK14=0
WIDTH="32"
IMPL="cuda_warp_per_row"
PRECISION="fp64"
BENCHMARK="spmv"
NCU_BIN="${NCU_BIN:-ncu}"
NSYS_BIN="${NSYS_BIN:-nsys}"
MODE="check"

usage() {
  cat <<'EOF'
Usage: bash scripts/profile_nsight.sh [options]
  --build-dir DIR
  --output-dir DIR
  --benchmark spmv|spmm
  --matrix PATH          Matrix Market path
  --bcsstk14             SpMM BCSSTK14 matrix
  --poisson N
  --width W              SpMM dense width, default 32
  --impl NAME
  --precision fp32|fp64
  --mode check|metrics|ncu|nsys

Outputs written under --output-dir:
  environment.txt
  ncu_query_metrics.txt          (--mode metrics)
  ncu_metrics.json               (--mode metrics, availability of each metric)
  profile_smoke.csv              (--mode ncu or --mode nsys)
  ncu_<impl>.ncu-rep             (--mode ncu)
  ncu_<impl>.csv                 (--mode ncu, raw page in base units)
  nsys_<impl>.nsys-rep           (--mode nsys)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --matrix) MATRIX_PATH="$2"; shift 2 ;;
    --bcsstk14) BCSSTK14=1; shift ;;
    --poisson) POISSON_N="$2"; shift 2 ;;
    --width) WIDTH="$2"; shift 2 ;;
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

if [[ "${BENCHMARK}" != "spmv" && "${BENCHMARK}" != "spmm" ]]; then
  echo "--benchmark must be spmv or spmm" >&2
  exit 1
fi

if [[ "${BENCHMARK}" == "spmv" ]]; then
  BENCH="${BUILD_DIR}/cpp/spmv_benchmark"
else
  BENCH="${BUILD_DIR}/cpp/spmm_benchmark"
  if [[ "${IMPL}" == "cuda_warp_per_row" ]]; then
    IMPL="cuda_warp"
  fi
fi

mkdir -p "${OUTPUT_DIR}"
{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "benchmark=${BENCHMARK}"
  echo "impl=${IMPL}"
  echo "precision=${PRECISION}"
  echo "build_dir=${BUILD_DIR}"
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version --format=csv || echo "nvidia-smi unavailable"
  command -v nvcc >/dev/null 2>&1 && nvcc --version || echo "nvcc unavailable"
  command -v "${NCU_BIN}" >/dev/null 2>&1 && "${NCU_BIN}" --version || echo "ncu unavailable"
  command -v "${NSYS_BIN}" >/dev/null 2>&1 && "${NSYS_BIN}" --version || echo "nsys unavailable"
} | tee "${OUTPUT_DIR}/environment.txt"

if [[ "${MODE}" == "check" ]]; then
  echo "Tool availability written to ${OUTPUT_DIR}/environment.txt"
  echo "Metric discovery is --mode metrics. Profiling remains pending until --mode ncu or --mode nsys is run on a GPU node."
  exit 0
fi

if [[ "${MODE}" == "metrics" ]]; then
  if ! command -v "${NCU_BIN}" >/dev/null 2>&1; then
    echo "ncu was not found. Load Nsight Compute or set NCU_BIN." >&2
    exit 1
  fi
  "${NCU_BIN}" --query-metrics > "${OUTPUT_DIR}/ncu_query_metrics.txt"
  echo "Wrote ${OUTPUT_DIR}/ncu_query_metrics.txt"
  python3 "${ROOT_DIR}/scripts/query_ncu_metrics.py" --output "${OUTPUT_DIR}/ncu_metrics.json"
  echo "Set NCU_METRICS to ncu_metrics_argument from ${OUTPUT_DIR}/ncu_metrics.json to collect only available metrics."
  exit 0
fi

if [[ ! -x "${BENCH}" ]]; then
  echo "missing ${BENCH}. Build a CUDA-enabled binary first." >&2
  exit 1
fi

if [[ "${BENCHMARK}" == "spmv" ]]; then
  BENCH_ARGS=(--precision "${PRECISION}" --impl "${IMPL}" --warmup 2 --repeats 5 --csv "${OUTPUT_DIR}/profile_smoke.csv")
  if [[ -n "${MATRIX_PATH}" ]]; then
    BENCH_ARGS+=(--matrix "${MATRIX_PATH}")
  elif [[ -n "${POISSON_N}" ]]; then
    BENCH_ARGS+=(--poisson "${POISSON_N}")
  else
    echo "provide --matrix PATH or --poisson N" >&2
    exit 1
  fi
else
  BENCH_ARGS=(--precision "${PRECISION}" --impl "${IMPL}" --width "${WIDTH}" --warmup 2 --repeats 5 --csv "${OUTPUT_DIR}/profile_smoke.csv")
  if [[ -n "${MATRIX_PATH}" ]]; then
    BENCH_ARGS+=(--matrix "${MATRIX_PATH}")
  elif [[ "${BCSSTK14}" -eq 1 ]]; then
    BENCH_ARGS+=(--bcsstk14)
  elif [[ -n "${POISSON_N}" ]]; then
    BENCH_ARGS+=(--poisson "${POISSON_N}")
  else
    echo "provide --matrix PATH, --poisson N or --bcsstk14 for SpMM profiling" >&2
    exit 1
  fi
fi

if [[ "${MODE}" == "ncu" ]]; then
  if ! command -v "${NCU_BIN}" >/dev/null 2>&1; then
    echo "ncu was not found. Nsight Compute profiling cannot run on this machine." >&2
    exit 1
  fi
  # Metric names vary by GPU and Nsight version. These are requested names, not
  # claims that every name exists. If ncu rejects a metric, rerun --mode metrics.
  METRICS="${NCU_METRICS:-$(cd "${ROOT_DIR}/scripts" && python3 -c 'import ncu_metrics; print(",".join(ncu_metrics.CANDIDATES))')}"
  "${NCU_BIN}" --metrics "${METRICS}" --target-processes all \
    --export "${OUTPUT_DIR}/ncu_${IMPL}" \
    "${BENCH}" "${BENCH_ARGS[@]}"
  "${NCU_BIN}" --import "${OUTPUT_DIR}/ncu_${IMPL}.ncu-rep" --csv --page raw --print-units base \
    > "${OUTPUT_DIR}/ncu_${IMPL}.csv"
  echo "Wrote ${OUTPUT_DIR}/ncu_${IMPL}.ncu-rep and ${OUTPUT_DIR}/ncu_${IMPL}.csv"
  echo "Wrote ${OUTPUT_DIR}/profile_smoke.csv"
  exit 0
fi

if [[ "${MODE}" == "nsys" ]]; then
  if ! command -v "${NSYS_BIN}" >/dev/null 2>&1; then
    echo "nsys was not found. Nsight Systems profiling cannot run on this machine." >&2
    exit 1
  fi
  "${NSYS_BIN}" profile --trace=cuda,nvtx,osrt --output "${OUTPUT_DIR}/nsys_${IMPL}" \
    "${BENCH}" "${BENCH_ARGS[@]}"
  echo "Wrote ${OUTPUT_DIR}/nsys_${IMPL}.nsys-rep"
  echo "Wrote ${OUTPUT_DIR}/profile_smoke.csv"
  exit 0
fi

echo "unknown --mode ${MODE}" >&2
exit 1

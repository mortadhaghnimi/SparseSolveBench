#!/usr/bin/env bash
# SuiteSparse SpMV/SpMM evaluation on one GPU. Submit with sbatch from a clean checkout:
#
#   python scripts/download_matrices.py --manifest data/matrices/suitesparse_manifest.json \
#       --archive-dir "$HOME/ssmc" --dest data/matrices      # once, on a node with internet
#   sbatch --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
#       --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,ARCHIVE_DIR=$HOME/ssmc \
#       scripts/slurm_suitesparse_eval.sbatch
#
# HEAD is cloned to node-local storage, so uncommitted changes are never measured.
# STEPS selects the stages; the default runs all of them.

#SBATCH --job-name=ssmc-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=slurm-ssmc-%j.out

set -euo pipefail

SOURCE_DIR="$(cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && pwd)"
GPU_LABEL="${GPU_LABEL:?set GPU_LABEL}"
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:?set CUDA_ARCHITECTURES, for example 90}"
ARCHIVE_DIR="${ARCHIVE_DIR:?set ARCHIVE_DIR to the SuiteSparse archive directory}"
OUTPUT_DIR="${OUTPUT_DIR:-${SOURCE_DIR}/results/suitesparse/${GPU_LABEL}_${SLURM_JOB_ID:-manual}}"
STEPS="${STEPS:-tests sanitizer spmv spmm ptxas ncu}"
RUNS="${RUNS:-0}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="${THREADS}" OMP_PROC_BIND=close

if command -v module >/dev/null 2>&1; then
  module load "${GCC_MODULE:-gcc/13.3.0}" "${CMAKE_MODULE:-cmake/3.28.3}" \
    "${CUDA_MODULE:-cuda/12.9}" "${PYTHON_MODULE:-python/3.12.3}"
fi
if [[ -e "${OUTPUT_DIR}/environment.txt" ]]; then
  echo "Refusing to overwrite ${OUTPUT_DIR}" >&2
  exit 1
fi

# /tmp is full on some shared nodes, so take the first location with 6 GB free.
WORK_DIR=""
for candidate in "${LOCAL_ROOT:-/tmp}" /dev/shm; do
  free_kb="$(df -Pk "${candidate}" 2>/dev/null | awk 'NR==2 {print $4}')"
  if [[ -w "${candidate}" && "${free_kb:-0}" -gt 6291456 ]]; then
    WORK_DIR="$(mktemp -d "${candidate}/${USER}-ssmc-XXXXXX")"
    break
  fi
done
if [[ -z "${WORK_DIR}" ]]; then
  echo "No node-local directory has 6 GB free." >&2
  exit 1
fi
trap 'rm -rf "${WORK_DIR}"' EXIT
export TMPDIR="${WORK_DIR}/tmp"
mkdir -p "${TMPDIR}" "${OUTPUT_DIR}"

COMMIT="$(git -C "${SOURCE_DIR}" rev-parse HEAD)"
ROOT_DIR="${WORK_DIR}/src"
BUILD_DIR="${WORK_DIR}/build"
git clone --quiet --no-hardlinks "${SOURCE_DIR}" "${ROOT_DIR}"
git -C "${ROOT_DIR}" checkout --quiet --detach "${COMMIT}"
cd "${ROOT_DIR}"
python3 scripts/download_matrices.py --manifest data/matrices/suitesparse_manifest.json \
  --archive-dir "${ARCHIVE_DIR}" --dest data/matrices | tee "${OUTPUT_DIR}/matrices.log"
(cd data/matrices && sha256sum ./*.mtx) >"${OUTPUT_DIR}/matrix_sha256.txt"
{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "job_id=${SLURM_JOB_ID:-manual}"
  echo "node=$(hostname -s)"
  echo "git_commit=$(git rev-parse HEAD)"
  echo "git_status=$(git status --porcelain | wc -l)"
  echo "gpu_label=${GPU_LABEL}"
  echo "cuda_architectures=${CUDA_ARCHITECTURES}"
  echo "steps=${STEPS}"
  echo "cpu_threads=${THREADS}"
  lscpu | grep -E "Model name|Socket|NUMA node\(s\)"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,ecc.mode.current,clocks.max.sm,clocks.max.mem --format=csv
  nvidia-smi
  nvcc --version
  g++ --version | head -n 1
} | tee "${OUTPUT_DIR}/environment.txt"

VOLTA=OFF
[[ "${CUDA_ARCHITECTURES}" == *70* ]] && VOLTA=ON
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DSPARSE_ENABLE_CUDA=ON \
  -DSPARSE_ENABLE_SM70="${VOLTA}" -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
  >"${OUTPUT_DIR}/cmake_configure.log"
cmake --build "${BUILD_DIR}" --parallel "${THREADS}" >"${OUTPUT_DIR}/cmake_build.log" 2>&1 \
  || { tail -n 40 "${OUTPUT_DIR}/cmake_build.log" >&2; exit 1; }
BIN="${BUILD_DIR}/cpp"

declare -A RESULT
has_step() { [[ " ${STEPS} " == *" $1 "* ]]; }

if has_step tests; then
  RESULT[tests]=0
  for name in sparse_cpu_tests sparse_gpu_tests sparse_spmm_tests sparse_spmm_gpu_tests; do
    code=0
    "${BIN}/${name}" >"${OUTPUT_DIR}/${name}.log" 2>&1 || code=$?
    tail -n 1 "${OUTPUT_DIR}/${name}.log"
    # Exit code 77 means skipped. On a GPU node that is a failure.
    [[ "${code}" -eq 0 ]] || RESULT[tests]="${code}"
  done
fi

if has_step sanitizer; then
  code=0
  BUILD_DIR="${BUILD_DIR}" LOG_DIR="${OUTPUT_DIR}/sanitizer_spmm" \
    bash scripts/run_spmm_sanitizer.sh >"${OUTPUT_DIR}/sanitizer_spmm.log" 2>&1 || code=$?
  RESULT[sanitizer]="${code}"
fi

if has_step spmv; then
  code=0
  python3 scripts/run_cross_arch_suite.py --suite data/experiments/suitesparse_suite.json \
    --benchmark "${BIN}/spmv_benchmark" --gpu-label "${GPU_LABEL}" --runs "${RUNS}" \
    --require-optional --output-dir "${OUTPUT_DIR}/spmv" >"${OUTPUT_DIR}/spmv.log" 2>&1 || code=$?
  RESULT[spmv]="${code}"
fi

if has_step spmm; then
  code=0
  python3 scripts/run_spmm_suite.py --benchmark "${BIN}/spmm_benchmark" \
    --gpu-label "${GPU_LABEL}" --runs "${RUNS}" \
    --output-dir "${OUTPUT_DIR}/spmm" >"${OUTPUT_DIR}/spmm.log" 2>&1 || code=$?
  RESULT[spmm]="${code}"
fi

if has_step ptxas; then
  code=0
  nvcc -std=c++17 -O3 -arch="sm_${CUDA_ARCHITECTURES%%[;,]*}" -Xptxas=-v \
    -Icpp/include -Icpp/cuda/include -c cpp/cuda/src/cuda_spmm.cu \
    -o "${TMPDIR}/cuda_spmm.o" >"${OUTPUT_DIR}/ptxas_cuda_spmm.log" 2>&1 || code=$?
  RESULT[ptxas]="${code}"
fi

if has_step ncu; then
  code=0
  python3 scripts/query_ncu_metrics.py --output "${OUTPUT_DIR}/ncu/metrics.json" \
    >"${OUTPUT_DIR}/ncu_query.log" 2>&1 || code=$?
  metrics="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ncu_metrics_argument"])' "${OUTPUT_DIR}/ncu/metrics.json")"
  profile() {
    local case_id="$1" width="$2" impl="$3"
    shift 3
    local stem="${case_id}_w${width}_${impl}"
    # Nine launches cover three cuSPARSE calls of up to three kernels each.
    ncu --metrics "${metrics}" --launch-count 9 --export "${TMPDIR}/${stem}" \
      "${BIN}/spmm_benchmark" "$@" --width "${width}" --precision fp64 --impl "${impl}" \
      --warmup 1 --repeats 1 --csv "${TMPDIR}/ncu.csv" >"${TMPDIR}/${stem}.log" 2>&1 \
      && ncu --import "${TMPDIR}/${stem}.ncu-rep" --csv --page raw --print-units base \
        >"${OUTPUT_DIR}/ncu/${stem}.csv" 2>>"${TMPDIR}/${stem}.log" \
      && python3 scripts/summarize_ncu.py --csv "${OUTPUT_DIR}/ncu/${stem}.csv" \
        --output "${OUTPUT_DIR}/ncu/${stem}.json" \
      || { code=1; cp "${TMPDIR}/${stem}.log" "${OUTPUT_DIR}/ncu/"; }
  }
  for impl in cuda_thread cuda_warp cuda_tiled1 cuda_tiled4 cuda_tiled8 cusparse; do
    for width in 8 32 128; do
      profile poisson512 "${width}" "${impl}" --poisson 512
    done
    for name in ${NCU_MATRICES-cant webbase-1M cop20k_A}; do
      profile "${name}" 32 "${impl}" --matrix "data/matrices/${name}.mtx"
    done
  done
  RESULT[ncu]="${code}"
fi

status=0
{
  for step in ${STEPS}; do
    echo "${step}_exit=${RESULT[${step}]-not_run}"
    [[ "${RESULT[${step}]-1}" -eq 0 ]] || status=1
  done
} >"${OUTPUT_DIR}/status.txt"
cat "${OUTPUT_DIR}/status.txt"
for step in ${STEPS}; do
  [[ "${RESULT[${step}]-1}" -eq 0 ]] || status=1
done
echo "FINAL_EXIT=${status} OUTPUT_DIR=${OUTPUT_DIR}"
exit "${status}"

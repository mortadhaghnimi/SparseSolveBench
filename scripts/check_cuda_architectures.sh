#!/usr/bin/env bash
# Report whether the loaded CUDA toolkit can compile the study architectures.
# SM70 / Tesla V100S requires CUDA 12.x. CUDA 13.0 removed Volta offline compilation.

set -euo pipefail

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Load a CUDA toolkit before checking architectures." >&2
  exit 1
fi

echo "nvcc --version"
nvcc --version
echo
echo "nvcc --list-gpu-arch"
arch_list="$(nvcc --list-gpu-arch)"
echo "${arch_list}"
echo

check_arch() {
  local sm="$1"
  local label="$2"
  if echo "${arch_list}" | grep -qx "compute_${sm}"; then
    echo "compute_${sm}: supported (${label})"
    return 0
  fi
  echo "compute_${sm}: not listed (${label})"
  return 1
}

status=0
check_arch 70 "Tesla V100S, optional" || true
check_arch 75 "Quadro RTX 8000" || status=1
check_arch 80 "A100, optional" || true
check_arch 90 "H100 NVL" || status=1

if echo "${arch_list}" | grep -qx "compute_70"; then
  echo "SM70 toolkit check: CUDA compiler can target Volta."
else
  echo "SM70 toolkit check: this toolkit cannot compile Tesla V100S code."
  echo "Use CUDA 12.x, for example cuda/12.9, for optional SM70 builds."
fi

exit "${status}"

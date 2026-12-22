#pragma once

#include <cstdint>
#include <string>
#include <type_traits>

namespace sparse {

using Index = std::int32_t;

template <typename T>
inline constexpr bool is_supported_scalar_v =
    std::is_same_v<T, float> || std::is_same_v<T, double>;

template <typename T>
inline const char* precision_name() {
  static_assert(is_supported_scalar_v<T>, "Only FP32 and FP64 are supported");
  if constexpr (std::is_same_v<T, float>) {
    return "fp32";
  } else {
    return "fp64";
  }
}

enum class Backend {
  Cpu,
  CudaThreadPerRow,
  CudaWarpPerRow,
  CudaShortRows,
  CudaAdaptive,
  CudaGeneratedLpr8,
  CudaGeneratedLpr16,
  Cusparse,
};

enum class CpuComputeKind {
  Reference,
  Serial,
  OpenMP,
};

inline const char* backend_name(Backend backend) {
  switch (backend) {
    case Backend::Cpu:
      return "cpu_reference";
    case Backend::CudaThreadPerRow:
      return "cuda_thread_per_row";
    case Backend::CudaWarpPerRow:
      return "cuda_warp_per_row";
    case Backend::CudaShortRows:
      return "cuda_short_rows";
    case Backend::CudaAdaptive:
      return "cuda_adaptive";
    case Backend::CudaGeneratedLpr8:
      return "cuda_generated_lpr8";
    case Backend::CudaGeneratedLpr16:
      return "cuda_generated_lpr16";
    case Backend::Cusparse:
      return "cusparse";
  }
  return "unknown";
}

inline const char* cpu_compute_name(CpuComputeKind kind) {
  switch (kind) {
    case CpuComputeKind::Reference:
      return "cpu_reference";
    case CpuComputeKind::Serial:
      return "cpu_serial_compute";
    case CpuComputeKind::OpenMP:
      return "cpu_openmp_compute";
  }
  return "unknown";
}

inline bool backend_from_string(const std::string& name, Backend* backend) {
  if (name == "cpu" || name == "cpu_reference") {
    *backend = Backend::Cpu;
    return true;
  }
  if (name == "cuda_thread_per_row" || name == "thread") {
    *backend = Backend::CudaThreadPerRow;
    return true;
  }
  if (name == "cuda_warp_per_row" || name == "warp") {
    *backend = Backend::CudaWarpPerRow;
    return true;
  }
  if (name == "cuda_short_rows" || name == "short") {
    *backend = Backend::CudaShortRows;
    return true;
  }
  if (name == "cuda_adaptive" || name == "adaptive") {
    *backend = Backend::CudaAdaptive;
    return true;
  }
  if (name == "cuda_generated_lpr8") {
    *backend = Backend::CudaGeneratedLpr8;
    return true;
  }
  if (name == "cuda_generated_lpr16") {
    *backend = Backend::CudaGeneratedLpr16;
    return true;
  }
  if (name == "cusparse") {
    *backend = Backend::Cusparse;
    return true;
  }
  return false;
}

inline bool cpu_compute_from_string(const std::string& name, CpuComputeKind* kind) {
  if (name == "cpu" || name == "cpu_reference") {
    *kind = CpuComputeKind::Reference;
    return true;
  }
  if (name == "cpu_serial_compute" || name == "cpu_serial") {
    *kind = CpuComputeKind::Serial;
    return true;
  }
  if (name == "cpu_openmp_compute" || name == "cpu_openmp") {
    *kind = CpuComputeKind::OpenMP;
    return true;
  }
  return false;
}

inline bool is_gpu_backend(Backend backend) { return backend != Backend::Cpu; }

}  // namespace sparse

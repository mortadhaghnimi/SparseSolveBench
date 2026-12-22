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
  Cusparse,
};

inline const char* backend_name(Backend backend) {
  switch (backend) {
    case Backend::Cpu:
      return "cpu";
    case Backend::CudaThreadPerRow:
      return "cuda_thread_per_row";
    case Backend::CudaWarpPerRow:
      return "cuda_warp_per_row";
    case Backend::Cusparse:
      return "cusparse";
  }
  return "unknown";
}

inline bool backend_from_string(const std::string& name, Backend* backend) {
  if (name == "cpu") {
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
  if (name == "cusparse") {
    *backend = Backend::Cusparse;
    return true;
  }
  return false;
}

}  // namespace sparse

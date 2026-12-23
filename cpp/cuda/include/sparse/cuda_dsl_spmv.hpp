#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/types.hpp"

#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace sparse {

enum class DslSpmvSchedule {
  Thread,
  Lpr8,
  Lpr16,
  Warp,
};

inline const char* dsl_schedule_name(DslSpmvSchedule schedule) {
  switch (schedule) {
    case DslSpmvSchedule::Thread:
      return "dsl_thread_per_row";
    case DslSpmvSchedule::Lpr8:
      return "dsl_subwarp_lpr8";
    case DslSpmvSchedule::Lpr16:
      return "dsl_subwarp_lpr16";
    case DslSpmvSchedule::Warp:
      return "dsl_warp_per_row";
  }
  return "unknown";
}

inline bool dsl_schedule_from_string(const std::string& name, DslSpmvSchedule* schedule) {
  if (name == "dsl_thread_per_row" || name == "thread") {
    *schedule = DslSpmvSchedule::Thread;
    return true;
  }
  if (name == "dsl_subwarp_lpr8" || name == "lpr8") {
    *schedule = DslSpmvSchedule::Lpr8;
    return true;
  }
  if (name == "dsl_subwarp_lpr16" || name == "lpr16") {
    *schedule = DslSpmvSchedule::Lpr16;
    return true;
  }
  if (name == "dsl_warp_per_row" || name == "warp") {
    *schedule = DslSpmvSchedule::Warp;
    return true;
  }
  return false;
}

template <typename T>
void launch_dsl_spmv(DslSpmvSchedule schedule, Index nrows, const Index* row_offsets,
                     const Index* col_indices, const T* values, const T* x, T* y,
                     cudaStream_t stream = nullptr);

template <typename T>
void cuda_dsl_spmv_host(DslSpmvSchedule schedule, const CsrMatrix<T>& matrix,
                       const std::vector<T>& x, std::vector<T>& y,
                       cudaStream_t stream = nullptr);

}  // namespace sparse

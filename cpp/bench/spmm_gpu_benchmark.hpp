#pragma once

#include "gpu_benchmark.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/cuda_spmm.hpp"

#include <string>
#include <vector>

namespace sparse {

struct SpmmGpuTiming {
  TimingStats kernel_event;
  TimingStats resident_wall;
  TimingStats per_call_wall;
  TimingStats oneshot_wall;
  std::string kernel_event_action;
  std::string resident_wall_action;
  std::string per_call_wall_action;
  std::string oneshot_wall_action;
};

template <typename T>
SpmmGpuTiming time_cuda_spmm(bool use_cusparse, SpmmSchedule schedule,
                             const CsrMatrix<T>& matrix, const std::vector<T>& dense_b,
                             Index width, int warmup, int repeats, std::vector<T>& dense_c);

}  // namespace sparse

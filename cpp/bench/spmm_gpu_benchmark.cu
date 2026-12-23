#include "gpu_benchmark.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmm.hpp"
#include "sparse/exception.hpp"

#include <chrono>
#include <string>
#include <vector>

namespace sparse {
namespace {

double host_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

}  // namespace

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
                             Index width, int warmup, int repeats, std::vector<T>& dense_c) {
  matrix.validate();
  validate_spmm_layout(matrix.ncols(), matrix.nrows(), width, width, width);
  dense_c.assign(static_cast<std::size_t>(matrix.nrows()) * static_cast<std::size_t>(width),
                 T(0));

  DeviceBuffer<Index> d_rows(matrix.row_offsets().size());
  DeviceBuffer<Index> d_cols(matrix.col_indices().size());
  DeviceBuffer<T> d_vals(matrix.values().size());
  DeviceBuffer<T> d_b(dense_b.size());
  DeviceBuffer<T> d_c(dense_c.size());
  d_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
  if (!matrix.col_indices().empty()) {
    d_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
    d_vals.copy_from_host(matrix.values().data(), matrix.values().size());
  }
  if (!dense_b.empty()) {
    d_b.copy_from_host(dense_b.data(), dense_b.size());
  }
  if (d_c.size() > 0) {
    SPARSE_CUDA_CHECK(cudaMemset(d_c.get(), 0, d_c.size() * sizeof(T)));
  }

  const bool cusparse_zero_fill = use_cusparse && matrix.nnz() == 0;
  CusparseHandle* handle = nullptr;
  CusparseCsrSpmm<T>* plan = nullptr;
  if (use_cusparse && matrix.nnz() > 0) {
    handle = new CusparseHandle();
    plan = new CusparseCsrSpmm<T>(*handle, matrix.nrows(), matrix.ncols(), matrix.nnz(),
                                  width, d_rows.get(), d_cols.get(), d_vals.get());
  }

  auto launch = [&]() {
    if (cusparse_zero_fill) {
      if (d_c.size() > 0) {
        SPARSE_CUDA_CHECK(cudaMemset(d_c.get(), 0, d_c.size() * sizeof(T)));
      }
      return;
    }
    if (use_cusparse) {
      plan->multiply(d_b.get(), d_c.get(), nullptr);
      return;
    }
    if (schedule == SpmmSchedule::ThreadPerRow) {
      launch_spmm_thread_per_row(matrix.nrows(), width, width, width, d_rows.get(),
                                 d_cols.get(), d_vals.get(), d_b.get(), d_c.get(), nullptr);
    } else {
      launch_spmm_warp_per_row(matrix.nrows(), width, width, width, d_rows.get(), d_cols.get(),
                               d_vals.get(), d_b.get(), d_c.get(), nullptr);
    }
  };

  for (int i = 0; i < warmup; ++i) {
    launch();
  }
  SPARSE_CUDA_CHECK(cudaDeviceSynchronize());

  CudaEvent start;
  CudaEvent stop;
  std::vector<double> kernel_samples;
  std::vector<double> resident_samples;
  std::vector<double> per_call_samples;
  std::vector<double> oneshot_samples;
  for (int i = 0; i < repeats; ++i) {
    SPARSE_CUDA_CHECK(cudaEventRecord(start.get()));
    launch();
    SPARSE_CUDA_CHECK(cudaEventRecord(stop.get()));
    SPARSE_CUDA_CHECK(cudaEventSynchronize(stop.get()));
    float kernel_ms = 0.0f;
    SPARSE_CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start.get(), stop.get()));
    kernel_samples.push_back(static_cast<double>(kernel_ms));

    const double r0 = host_ms();
    launch();
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    resident_samples.push_back(host_ms() - r0);

    const double p0 = host_ms();
    if (!dense_b.empty()) {
      d_b.copy_from_host(dense_b.data(), dense_b.size());
    }
    launch();
    if (!dense_c.empty()) {
      d_c.copy_to_host(dense_c.data(), dense_c.size());
    }
    per_call_samples.push_back(host_ms() - p0);

    const double o0 = host_ms();
    if (use_cusparse) {
      cusparse_spmm_host(matrix, dense_b, width, dense_c);
    } else {
      cuda_spmm_host(schedule, matrix, dense_b, width, dense_c);
    }
    oneshot_samples.push_back(host_ms() - o0);
  }

  delete plan;
  delete handle;
  if (!dense_c.empty()) {
    d_c.copy_to_host(dense_c.data(), dense_c.size());
  }

  SpmmGpuTiming timing;
  timing.kernel_event = summarize_timings(kernel_samples);
  timing.resident_wall = summarize_timings(resident_samples);
  timing.per_call_wall = summarize_timings(per_call_samples);
  timing.oneshot_wall = summarize_timings(oneshot_samples);
  if (cusparse_zero_fill) {
    timing.kernel_event_action = "cudaMemset C to zero; cuSPARSE SpMM was not launched";
    timing.resident_wall_action =
        "cudaMemset C to zero plus device synchronization; cuSPARSE SpMM was not launched";
    timing.per_call_wall_action =
        "H2D(B) + cudaMemset C to zero + D2H(C); cuSPARSE SpMM was not launched";
    timing.oneshot_wall_action =
        "host zero-fill of C; allocation/upload/cuSPARSE setup were skipped for nnz=0";
  } else if (use_cusparse) {
    timing.kernel_event_action = "resident cuSPARSE SpMM";
    timing.resident_wall_action = "resident cuSPARSE SpMM plus device synchronization";
    timing.per_call_wall_action = "H2D(B) + cuSPARSE SpMM + D2H(C)";
    timing.oneshot_wall_action = "allocation, upload, cuSPARSE setup, and SpMM";
  } else {
    timing.kernel_event_action = "resident custom SpMM kernel";
    timing.resident_wall_action = "resident custom SpMM kernel plus device synchronization";
    timing.per_call_wall_action = "H2D(B) + custom SpMM + D2H(C)";
    timing.oneshot_wall_action = "allocation, upload, and custom SpMM";
  }
  return timing;
}

template SpmmGpuTiming time_cuda_spmm<float>(bool, SpmmSchedule, const CsrMatrix<float>&,
                                             const std::vector<float>&, Index, int, int,
                                             std::vector<float>&);
template SpmmGpuTiming time_cuda_spmm<double>(bool, SpmmSchedule, const CsrMatrix<double>&,
                                              const std::vector<double>&, Index, int, int,
                                              std::vector<double>&);

}  // namespace sparse

#include "gpu_benchmark.hpp"

#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmv.hpp"
#include "sparse/exception.hpp"
#include "sparse/matrix_stats.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace sparse {
namespace {

float event_ms(const CudaEvent& start, const CudaEvent& stop) {
  float ms = 0.0f;
  SPARSE_CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
  return ms;
}

double host_ms(std::chrono::steady_clock::time_point start,
               std::chrono::steady_clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

template <typename T>
class PinnedBuffer {
 public:
  explicit PinnedBuffer(std::size_t count) : count_(count) {
    if (count_ == 0) {
      return;
    }
    SPARSE_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
  }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  ~PinnedBuffer() {
    if (ptr_ != nullptr) {
      cudaFreeHost(ptr_);
    }
  }
  T* get() { return ptr_; }
  const T* get() const { return ptr_; }
  std::size_t size() const { return count_; }

 private:
  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

template <typename T>
void launch_compute(Backend backend, CusparseCsrSpmv<T>* plan, Index nrows,
                    const Index* rows, const Index* cols, const T* vals, const T* x, T* y) {
  if (nrows == 0) {
    return;
  }
  if (backend == Backend::Cusparse && plan == nullptr) {
    return;
  }
  if (backend == Backend::CudaThreadPerRow) {
    launch_spmv_thread_per_row(nrows, rows, cols, vals, x, y);
  } else if (backend == Backend::CudaWarpPerRow) {
    launch_spmv_warp_per_row(nrows, rows, cols, vals, x, y);
  } else if (backend == Backend::CudaShortRows) {
    launch_spmv_short_rows(nrows, rows, cols, vals, x, y);
  } else if (backend == Backend::CudaGeneratedLpr8 ||
             backend == Backend::CudaGeneratedLpr16) {
    launch_spmv_generated(backend, nrows, rows, cols, vals, x, y);
  } else if (backend == Backend::Cusparse) {
    if (plan == nullptr) {
      throw SparseError("cuSPARSE plan was not created");
    }
    plan->multiply_prepared();
  } else {
    throw SparseError("GPU benchmark requires a GPU backend");
  }
}

template <typename T>
void prepare_compute(Backend backend, CusparseCsrSpmv<T>* plan, const T* x, T* y) {
  if (backend == Backend::Cusparse) {
    if (plan == nullptr) {
      return;
    }
    plan->prepare(x, y);
  }
}

}  // namespace

template <typename T>
BenchmarkRecord benchmark_gpu_spmv(Backend backend, const CsrMatrix<T>& matrix,
                                  const std::vector<T>& x, const std::string& matrix_name,
                                  int warmup, int repeats) {
  if (!cuda_device_available()) {
    throw SparseError("GPU benchmark requires a CUDA device");
  }
  if (backend == Backend::Cpu) {
    throw SparseError("benchmark_gpu_spmv does not run the CPU backend");
  }
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("benchmark_gpu_spmv: x length must equal ncols");
  }
  if (warmup < 0 || repeats < 1) {
    throw SparseError("benchmark_gpu_spmv: warmup must be >= 0 and repeats >= 1");
  }

  const Backend resolved = resolve_cuda_backend(backend, characterize_csr(matrix));

  BenchmarkRecord record;
  record.device = cuda_device_name();
  record.implementation = backend_name(backend);
  if (backend == Backend::CudaAdaptive) {
    record.implementation = std::string("cuda_adaptive:") + backend_name(resolved);
  }
  record.precision = precision_name<T>();
  record.matrix_name = matrix_name;
  record.nrows = matrix.nrows();
  record.ncols = matrix.ncols();
  record.nnz = matrix.nnz();
  record.warmup = warmup;
  record.repeats = repeats;
  record.correctness = verify_against_cpu(backend, matrix, x);

  PinnedBuffer<T> pinned_x(x.size());
  PinnedBuffer<T> pinned_y(static_cast<std::size_t>(matrix.nrows()));
  for (std::size_t i = 0; i < x.size(); ++i) {
    pinned_x.get()[i] = x[i];
  }

  DeviceBuffer<Index> d_rows(matrix.row_offsets().size());
  DeviceBuffer<Index> d_cols(matrix.col_indices().size());
  DeviceBuffer<T> d_vals(matrix.values().size());
  DeviceBuffer<T> d_x(x.size());
  DeviceBuffer<T> d_y(static_cast<std::size_t>(matrix.nrows()));

  d_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
  if (!matrix.col_indices().empty()) {
    d_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
    d_vals.copy_from_host(matrix.values().data(), matrix.values().size());
  }
  if (!x.empty()) {
    SPARSE_CUDA_CHECK(cudaMemcpy(d_x.get(), pinned_x.get(), x.size() * sizeof(T),
                                 cudaMemcpyHostToDevice));
  }

  std::unique_ptr<CusparseHandle> handle;
  std::unique_ptr<CusparseCsrSpmv<T>> plan;
  if (resolved == Backend::Cusparse && matrix.nnz() > 0) {
    handle = std::make_unique<CusparseHandle>();
    plan = std::make_unique<CusparseCsrSpmv<T>>(*handle, matrix.nrows(), matrix.ncols(),
                                               matrix.nnz(), d_rows.get(), d_cols.get(),
                                               d_vals.get());
  }

  auto copy_x = [&]() {
    if (!x.empty()) {
      SPARSE_CUDA_CHECK(cudaMemcpyAsync(d_x.get(), pinned_x.get(), x.size() * sizeof(T),
                                        cudaMemcpyHostToDevice));
    }
  };
  auto copy_y = [&]() {
    if (pinned_y.size() > 0) {
      SPARSE_CUDA_CHECK(cudaMemcpyAsync(pinned_y.get(), d_y.get(),
                                        pinned_y.size() * sizeof(T),
                                        cudaMemcpyDeviceToHost));
    }
  };

  prepare_compute(resolved, plan.get(), d_x.get(), d_y.get());
  for (int i = 0; i < warmup; ++i) {
    launch_compute(resolved, plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(),
                   d_vals.get(), d_x.get(), d_y.get());
  }
  SPARSE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> kernel_event_samples;
  kernel_event_samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    CudaEvent start;
    CudaEvent stop;
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    SPARSE_CUDA_CHECK(cudaEventRecord(start.get()));
    launch_compute(resolved, plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(),
                   d_vals.get(), d_x.get(), d_y.get());
    SPARSE_CUDA_CHECK(cudaEventRecord(stop.get()));
    SPARSE_CUDA_CHECK(cudaEventSynchronize(stop.get()));
    kernel_event_samples.push_back(static_cast<double>(event_ms(start, stop)));
  }

  std::vector<double> resident_wall_samples;
  resident_wall_samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto wall_start = std::chrono::steady_clock::now();
    launch_compute(resolved, plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(),
                   d_vals.get(), d_x.get(), d_y.get());
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto wall_stop = std::chrono::steady_clock::now();
    resident_wall_samples.push_back(host_ms(wall_start, wall_stop));
  }

  for (int i = 0; i < warmup; ++i) {
    copy_x();
    prepare_compute(resolved, plan.get(), d_x.get(), d_y.get());
    launch_compute(resolved, plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(),
                   d_vals.get(), d_x.get(), d_y.get());
    copy_y();
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
  }

  std::vector<double> per_call_wall_samples;
  std::vector<double> h2d_event_samples;
  std::vector<double> d2h_event_samples;
  per_call_wall_samples.reserve(static_cast<std::size_t>(repeats));
  h2d_event_samples.reserve(static_cast<std::size_t>(repeats));
  d2h_event_samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    CudaEvent h2d_start, h2d_stop, d2h_start, d2h_stop;
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto wall_start = std::chrono::steady_clock::now();
    SPARSE_CUDA_CHECK(cudaEventRecord(h2d_start.get()));
    copy_x();
    SPARSE_CUDA_CHECK(cudaEventRecord(h2d_stop.get()));
    prepare_compute(resolved, plan.get(), d_x.get(), d_y.get());
    launch_compute(resolved, plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(),
                   d_vals.get(), d_x.get(), d_y.get());
    SPARSE_CUDA_CHECK(cudaEventRecord(d2h_start.get()));
    copy_y();
    SPARSE_CUDA_CHECK(cudaEventRecord(d2h_stop.get()));
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto wall_stop = std::chrono::steady_clock::now();
    per_call_wall_samples.push_back(host_ms(wall_start, wall_stop));
    h2d_event_samples.push_back(static_cast<double>(event_ms(h2d_start, h2d_stop)));
    d2h_event_samples.push_back(static_cast<double>(event_ms(d2h_start, d2h_stop)));
  }

  std::vector<double> oneshot_wall_samples;
  oneshot_wall_samples.reserve(static_cast<std::size_t>(repeats));
  const int oneshot_warmup = warmup > 0 ? 1 : 0;
  for (int i = 0; i < oneshot_warmup + repeats; ++i) {
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto wall_start = std::chrono::steady_clock::now();

    DeviceBuffer<Index> cold_rows(matrix.row_offsets().size());
    DeviceBuffer<Index> cold_cols(matrix.col_indices().size());
    DeviceBuffer<T> cold_vals(matrix.values().size());
    DeviceBuffer<T> cold_x(x.size());
    DeviceBuffer<T> cold_y(static_cast<std::size_t>(matrix.nrows()));
    cold_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
    if (!matrix.col_indices().empty()) {
      cold_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
      cold_vals.copy_from_host(matrix.values().data(), matrix.values().size());
    }
    if (!x.empty()) {
      SPARSE_CUDA_CHECK(cudaMemcpy(cold_x.get(), pinned_x.get(), x.size() * sizeof(T),
                                   cudaMemcpyHostToDevice));
    }

    std::unique_ptr<CusparseHandle> cold_handle;
    std::unique_ptr<CusparseCsrSpmv<T>> cold_plan;
    if (resolved == Backend::Cusparse && matrix.nnz() > 0) {
      cold_handle = std::make_unique<CusparseHandle>();
      cold_plan = std::make_unique<CusparseCsrSpmv<T>>(
          *cold_handle, matrix.nrows(), matrix.ncols(), matrix.nnz(), cold_rows.get(),
          cold_cols.get(), cold_vals.get());
      cold_plan->prepare(cold_x.get(), cold_y.get());
    }
    launch_compute(resolved, cold_plan.get(), matrix.nrows(), cold_rows.get(),
                   cold_cols.get(), cold_vals.get(), cold_x.get(), cold_y.get());
    if (pinned_y.size() > 0) {
      SPARSE_CUDA_CHECK(cudaMemcpy(pinned_y.get(), cold_y.get(),
                                   pinned_y.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto wall_stop = std::chrono::steady_clock::now();
    if (i >= oneshot_warmup) {
      oneshot_wall_samples.push_back(host_ms(wall_start, wall_stop));
    }
  }

  copy_x();
  prepare_compute(resolved, plan.get(), d_x.get(), d_y.get());
  launch_compute(resolved, plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(),
                 d_vals.get(), d_x.get(), d_y.get());
  copy_y();
  SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<T> y_gpu(pinned_y.size());
  for (std::size_t i = 0; i < y_gpu.size(); ++i) {
    y_gpu[i] = pinned_y.get()[i];
  }
  const auto y_cpu = cpu_spmv(matrix, x);
  require_spmv_close(matrix, x, y_cpu, y_gpu, record.implementation + " post-timing");

  record.kernel_event = summarize_timings(kernel_event_samples);
  record.resident_wall = summarize_timings(resident_wall_samples);
  record.per_call_wall = summarize_timings(per_call_wall_samples);
  record.oneshot_wall = summarize_timings(oneshot_wall_samples);
  record.h2d_event = summarize_timings(h2d_event_samples);
  record.d2h_event = summarize_timings(d2h_event_samples);
  return record;
}

template BenchmarkRecord benchmark_gpu_spmv<float>(Backend, const CsrMatrix<float>&,
                                                   const std::vector<float>&,
                                                   const std::string&, int, int);
template BenchmarkRecord benchmark_gpu_spmv<double>(Backend, const CsrMatrix<double>&,
                                                    const std::vector<double>&,
                                                    const std::string&, int, int);

}  // namespace sparse

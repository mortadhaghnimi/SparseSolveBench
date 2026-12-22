#include "gpu_benchmark.hpp"

#include "sparse/backend.hpp"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmv.hpp"
#include "sparse/exception.hpp"

#include <memory>
#include <vector>

namespace sparse {
namespace {

float elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
  float ms = 0.0f;
  SPARSE_CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
  return ms;
}

template <typename T>
void launch_backend(Backend backend, CusparseHandle* cusparse_handle,
                    CusparseCsrSpmv<T>* cusparse_plan, Index nrows, const Index* rows,
                    const Index* cols, const T* vals, const T* x, T* y) {
  if (backend == Backend::CudaThreadPerRow) {
    launch_spmv_thread_per_row(nrows, rows, cols, vals, x, y);
  } else if (backend == Backend::CudaWarpPerRow) {
    launch_spmv_warp_per_row(nrows, rows, cols, vals, x, y);
  } else if (backend == Backend::Cusparse) {
    if (cusparse_handle == nullptr || cusparse_plan == nullptr) {
      throw SparseError("cuSPARSE plan was not created");
    }
    cusparse_plan->multiply(x, y);
  } else {
    throw SparseError("benchmark_gpu_spmv requires a GPU backend");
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

  DeviceBuffer<Index> d_rows(matrix.row_offsets().size());
  DeviceBuffer<Index> d_cols(matrix.col_indices().size());
  DeviceBuffer<T> d_vals(matrix.values().size());
  DeviceBuffer<T> d_x(x.size());
  DeviceBuffer<T> d_y(static_cast<std::size_t>(matrix.nrows()));
  std::vector<T> y(static_cast<std::size_t>(matrix.nrows()), T(0));

  CudaEvent matrix_h2d_start;
  CudaEvent matrix_h2d_stop;
  SPARSE_CUDA_CHECK(cudaEventRecord(matrix_h2d_start.get()));
  d_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
  if (!matrix.col_indices().empty()) {
    d_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
    d_vals.copy_from_host(matrix.values().data(), matrix.values().size());
  }
  SPARSE_CUDA_CHECK(cudaEventRecord(matrix_h2d_stop.get()));
  SPARSE_CUDA_CHECK(cudaEventSynchronize(matrix_h2d_stop.get()));
  const double matrix_h2d_ms =
      static_cast<double>(elapsed_ms(matrix_h2d_start, matrix_h2d_stop));

  CusparseHandle handle;
  std::unique_ptr<CusparseCsrSpmv<T>> plan;
  if (backend == Backend::Cusparse) {
    plan = std::make_unique<CusparseCsrSpmv<T>>(handle, matrix.nrows(), matrix.ncols(),
                                               matrix.nnz(), d_rows.get(), d_cols.get(),
                                               d_vals.get());
  }

  auto run_once = [&](std::vector<double>* h2d, std::vector<double>* kernel,
                      std::vector<double>* d2h, std::vector<double>* e2e) {
    CudaEvent e2e_start, h2d_start, h2d_stop, kernel_start, kernel_stop, d2h_start, d2h_stop,
        e2e_stop;
    SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
    SPARSE_CUDA_CHECK(cudaEventRecord(e2e_start.get()));
    SPARSE_CUDA_CHECK(cudaEventRecord(h2d_start.get()));
    if (!x.empty()) {
      SPARSE_CUDA_CHECK(cudaMemcpyAsync(d_x.get(), x.data(), x.size() * sizeof(T),
                                        cudaMemcpyHostToDevice));
    }
    SPARSE_CUDA_CHECK(cudaEventRecord(h2d_stop.get()));
    SPARSE_CUDA_CHECK(cudaEventRecord(kernel_start.get()));
    if (matrix.nrows() > 0) {
      launch_backend(backend, backend == Backend::Cusparse ? &handle : nullptr,
                     plan.get(), matrix.nrows(), d_rows.get(), d_cols.get(), d_vals.get(),
                     d_x.get(), d_y.get());
    }
    SPARSE_CUDA_CHECK(cudaEventRecord(kernel_stop.get()));
    SPARSE_CUDA_CHECK(cudaEventRecord(d2h_start.get()));
    if (!y.empty()) {
      SPARSE_CUDA_CHECK(cudaMemcpyAsync(y.data(), d_y.get(), y.size() * sizeof(T),
                                        cudaMemcpyDeviceToHost));
    }
    SPARSE_CUDA_CHECK(cudaEventRecord(d2h_stop.get()));
    SPARSE_CUDA_CHECK(cudaEventRecord(e2e_stop.get()));
    SPARSE_CUDA_CHECK(cudaEventSynchronize(e2e_stop.get()));

    if (h2d != nullptr) {
      h2d->push_back(static_cast<double>(elapsed_ms(h2d_start, h2d_stop)));
      kernel->push_back(static_cast<double>(elapsed_ms(kernel_start, kernel_stop)));
      d2h->push_back(static_cast<double>(elapsed_ms(d2h_start, d2h_stop)));
      e2e->push_back(static_cast<double>(elapsed_ms(e2e_start, e2e_stop)));
    }
  };

  for (int i = 0; i < warmup; ++i) {
    run_once(nullptr, nullptr, nullptr, nullptr);
  }

  std::vector<double> h2d_samples, kernel_samples, d2h_samples, e2e_samples;
  h2d_samples.reserve(static_cast<std::size_t>(repeats));
  kernel_samples.reserve(static_cast<std::size_t>(repeats));
  d2h_samples.reserve(static_cast<std::size_t>(repeats));
  e2e_samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    run_once(&h2d_samples, &kernel_samples, &d2h_samples, &e2e_samples);
  }

  BenchmarkRecord record;
  record.device = cuda_device_name();
  record.implementation = backend_name(backend);
  record.precision = precision_name<T>();
  record.matrix_name = matrix_name;
  record.nrows = matrix.nrows();
  record.ncols = matrix.ncols();
  record.nnz = matrix.nnz();
  record.warmup = warmup;
  record.repeats = repeats;
  record.matrix_h2d.median_ms = matrix_h2d_ms;
  record.matrix_h2d.min_ms = matrix_h2d_ms;
  record.matrix_h2d.max_ms = matrix_h2d_ms;
  record.h2d = summarize_timings(h2d_samples);
  record.kernel = summarize_timings(kernel_samples);
  record.d2h = summarize_timings(d2h_samples);
  record.end_to_end = summarize_timings(e2e_samples);
  return record;
}

template BenchmarkRecord benchmark_gpu_spmv<float>(Backend, const CsrMatrix<float>&,
                                                   const std::vector<float>&,
                                                   const std::string&, int, int);
template BenchmarkRecord benchmark_gpu_spmv<double>(Backend, const CsrMatrix<double>&,
                                                    const std::vector<double>&,
                                                    const std::string&, int, int);

}  // namespace sparse

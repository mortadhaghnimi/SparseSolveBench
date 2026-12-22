#include "check.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"
#include "sparse/matrix_stats.hpp"

#ifdef SPARSE_HAS_CUDA
#include "sparse/cuda_spmv.hpp"
#include <cuda_runtime.h>
#endif

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "sparse/types.hpp"

#ifndef SPARSE_TEST_DATA_DIR
#define SPARSE_TEST_DATA_DIR "cpp/tests/data"
#endif
#ifndef SPARSE_MATRIX_DIR
#define SPARSE_MATRIX_DIR "data/matrices"
#endif

namespace {

constexpr int kSkipReturnCode = 77;

std::string data_path(const std::string& name) {
  return std::string(SPARSE_TEST_DATA_DIR) + "/" + name;
}

template <typename T>
void compare_backends(const sparse::CsrMatrix<T>& matrix, const std::vector<T>& x,
                      T atol, T rtol, const std::string& label) {
  const auto y_cpu = sparse::cpu_spmv(matrix, x);
  const sparse::Backend backends[] = {
      sparse::Backend::CudaThreadPerRow, sparse::Backend::CudaWarpPerRow,
      sparse::Backend::CudaShortRows,    sparse::Backend::CudaAdaptive,
      sparse::Backend::CudaGeneratedLpr8, sparse::Backend::CudaGeneratedLpr16,
      sparse::Backend::Cusparse};
  for (sparse::Backend backend : backends) {
    std::vector<T> y_gpu;
    sparse::spmv(backend, matrix, x, y_gpu);
    const auto report = sparse::compare_spmv(matrix, x, y_cpu, y_gpu, atol, rtol);
    CHECK_MSG(report.passed, label + " " + sparse::backend_name(backend) + " " +
                                 sparse::format_error_report(report));
  }
}

template <typename T>
void run_precision_suite() {
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);
  const std::string tag = sparse::precision_name<T>();

  sparse_test::begin("gpu_known_product_" + tag);
  sparse::CsrMatrix<T> known(3, 3, {0, 2, 3, 5}, {0, 2, 1, 0, 2},
                             {T(2), T(1), T(3), T(4), T(5)});
  compare_backends(known, {T(1), T(2), T(3)}, atol, rtol, "known");
  sparse_test::pass();

  sparse_test::begin("gpu_empty_rows_" + tag);
  sparse::CsrMatrix<T> empty_rows(4, 3, {0, 1, 1, 3, 3}, {2, 0, 1}, {T(5), T(1), T(2)});
  compare_backends(empty_rows, {T(4), T(5), T(6)}, atol, rtol, "empty_rows");
  sparse_test::pass();

  sparse_test::begin("gpu_irregular_rows_" + tag);
  sparse::CsrMatrix<T> irregular(4, 5, {0, 1, 4, 5, 8}, {0, 0, 2, 4, 3, 1, 2, 4},
                                 {T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8)});
  compare_backends(irregular, {T(1), T(1), T(1), T(1), T(1)}, atol, rtol, "irregular");
  sparse_test::pass();

  sparse_test::begin("gpu_rectangular_" + tag);
  sparse::CsrMatrix<T> rect(2, 4, {0, 2, 4}, {0, 3, 1, 2}, {T(1), T(2), T(3), T(4)});
  compare_backends(rect, {T(1), T(2), T(3), T(4)}, atol, rtol, "rectangular");
  sparse_test::pass();

  sparse_test::begin("gpu_random_" + tag);
  const auto random = sparse::random_csr<T>(64, 48, 0, 17, 12345u);
  const auto x = sparse::deterministic_vector<T>(48, 99u);
  compare_backends(random, x, atol, rtol, "random");
  sparse_test::pass();

  sparse_test::begin("gpu_poisson_" + tag);
  const auto poisson = sparse::poisson_2d<T>(12);
  const auto xp = sparse::deterministic_vector<T>(poisson.ncols(), 3u);
  compare_backends(poisson, xp, atol, rtol, "poisson");
  CHECK(sparse::select_adaptive_backend(sparse::characterize_csr(poisson)) ==
        sparse::Backend::CudaShortRows);
  sparse_test::pass();

  sparse_test::begin("gpu_skewed_and_long_rows_" + tag);
  const auto skewed = sparse::skewed_csr<T>(24, 40, 4, 20, 4, 17u);
  compare_backends(skewed, sparse::deterministic_vector<T>(40, 19u), atol, rtol, "skewed");
  const auto generated_long = sparse::long_row_csr<T>(8, 48, 36, 23u);
  compare_backends(generated_long, sparse::deterministic_vector<T>(48, 29u), atol, rtol,
                   "generated_long_rows");
  CHECK(sparse::select_adaptive_backend(sparse::characterize_csr(generated_long)) ==
        sparse::Backend::CudaWarpPerRow);
  sparse_test::pass();

  sparse_test::begin("gpu_matrix_market_" + tag);
  const auto mm = sparse::load_matrix_market_as<T>(data_path("tiny_general_3x3.mtx"));
  compare_backends(mm, {T(1), T(1), T(1)}, atol, rtol, "matrix_market");
  sparse_test::pass();

  sparse_test::begin("gpu_zero_nnz_" + tag);
  sparse::CsrMatrix<T> zero(3, 3, {0, 0, 0, 0}, {}, {});
  compare_backends(zero, {T(1), T(2), T(3)}, atol, rtol, "zero_nnz");
  std::cout << "  executed device kernels for zero-nnz custom backends; "
               "cuSPARSE uses the documented empty-matrix zero fill\n";
  sparse_test::pass();

  sparse_test::begin("gpu_nondefault_stream_" + tag);
  sparse::CsrMatrix<T> known_stream(3, 3, {0, 2, 3, 5}, {0, 2, 1, 0, 2},
                                    {T(2), T(1), T(3), T(4), T(5)});
  const auto y_cpu = sparse::cpu_spmv(known_stream, {T(1), T(2), T(3)});
  std::vector<T> y_gpu;
#ifdef SPARSE_HAS_CUDA
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreate(&stream) == cudaSuccess);
  sparse::cuda_spmv_host(sparse::Backend::CudaWarpPerRow, known_stream, {T(1), T(2), T(3)},
                         y_gpu, stream);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
#else
  sparse::spmv(sparse::Backend::CudaThreadPerRow, known_stream, {T(1), T(2), T(3)}, y_gpu);
#endif
  CHECK(sparse::compare_spmv(known_stream, {T(1), T(2), T(3)}, y_cpu, y_gpu, atol, rtol)
            .passed);
  sparse_test::pass();

  sparse_test::begin("gpu_long_and_empty_" + tag);
  std::vector<sparse::Index> offsets = {0, 40};
  std::vector<sparse::Index> cols(40);
  std::vector<T> vals(40, T(1));
  for (int i = 0; i < 40; ++i) {
    cols[static_cast<std::size_t>(i)] = i;
  }
  sparse::CsrMatrix<T> long_row(1, 40, offsets, cols, vals);
  compare_backends(long_row, sparse::deterministic_vector<T>(40, 5u), atol, rtol, "long_row");
  sparse::CsrMatrix<T> many_empty(8, 2, {0, 1, 1, 1, 1, 2, 2, 2, 2}, {0, 1}, {T(1), T(2)});
  compare_backends(many_empty, {T(3), T(4)}, atol, rtol, "many_empty");
  sparse_test::pass();

  sparse_test::begin("gpu_bcsstk14_" + tag);
  const std::string path = std::string(SPARSE_MATRIX_DIR) + "/bcsstk14.mtx";
  std::ifstream probe(path);
  CHECK_MSG(static_cast<bool>(probe), "BCSSTK14 matrix file is required: " + path);
  if (probe) {
    const auto bcsstk14 = sparse::load_matrix_market_as<T>(path);
    CHECK(bcsstk14.nrows() == 1806);
    CHECK(bcsstk14.nnz() == 63454);
    const auto xb = sparse::deterministic_vector<T>(bcsstk14.ncols(), 20261221u);
    compare_backends(bcsstk14, xb, atol, rtol, "bcsstk14");
  }
  sparse_test::pass();
}

}  // namespace

int main() {
  if (!sparse::cuda_compiled()) {
    std::cout << "SKIPPED: GPU tests require a CUDA-enabled build.\n";
    return kSkipReturnCode;
  }
  if (!sparse::cuda_device_available()) {
    std::cout << "SKIPPED: GPU tests require a CUDA device. No CUDA device is available "
                 "to this process.\n";
    return kSkipReturnCode;
  }

  std::cout << "CUDA device: " << sparse::cuda_device_name() << "\n";
  try {
    run_precision_suite<float>();
    run_precision_suite<double>();
  } catch (const std::exception& ex) {
    sparse_test::fail(std::string("unhandled exception: ") + ex.what());
  }

  std::cout << "GPU tests: " << sparse_test::ctx().checks << " checks, "
            << sparse_test::ctx().failures << " failures\n";
  return sparse_test::ctx().failures == 0 ? 0 : 1;
}

#include "check.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"

#include <iostream>
#include <string>
#include <vector>

#ifndef SPARSE_TEST_DATA_DIR
#define SPARSE_TEST_DATA_DIR "cpp/tests/data"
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
  const sparse::Backend backends[] = {sparse::Backend::CudaThreadPerRow,
                                      sparse::Backend::CudaWarpPerRow,
                                      sparse::Backend::Cusparse};
  for (sparse::Backend backend : backends) {
    std::vector<T> y_gpu;
    sparse::spmv(backend, matrix, x, y_gpu);
    const auto report = sparse::compare_vectors(y_cpu, y_gpu, atol, rtol);
    CHECK_MSG(report.passed, label + " " + sparse::backend_name(backend) + " " +
                                 sparse::format_error_report(report));
  }
}

template <typename T>
void run_precision_suite() {
  const T atol = std::is_same_v<T, float> ? T(1e-5) : T(1e-12);
  const T rtol = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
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
  sparse_test::pass();

  sparse_test::begin("gpu_matrix_market_" + tag);
  const auto mm = sparse::load_matrix_market_as<T>(data_path("tiny_general_3x3.mtx"));
  compare_backends(mm, {T(1), T(1), T(1)}, atol, rtol, "matrix_market");
  sparse_test::pass();

  sparse_test::begin("gpu_zero_nnz_" + tag);
  sparse::CsrMatrix<T> zero(3, 3, {0, 0, 0, 0}, {}, {});
  compare_backends(zero, {T(1), T(2), T(3)}, atol, rtol, "zero_nnz");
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

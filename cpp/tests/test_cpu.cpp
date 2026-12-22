#include "check.hpp"
#include "gpu_benchmark.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef SPARSE_TEST_DATA_DIR
#define SPARSE_TEST_DATA_DIR "cpp/tests/data"
#endif
#ifndef SPARSE_MATRIX_DIR
#define SPARSE_MATRIX_DIR "data/matrices"
#endif

namespace {

std::string data_path(const std::string& name) {
  return std::string(SPARSE_TEST_DATA_DIR) + "/" + name;
}

template <typename T>
void check_known_product() {
  sparse_test::begin(std::string("known_product_") + sparse::precision_name<T>());
  // A = [[2, 0, 1],
  //      [0, 3, 0],
  //      [4, 0, 5]]
  sparse::CsrMatrix<T> matrix(
      3, 3, {0, 2, 3, 5}, {0, 2, 1, 0, 2}, {T(2), T(1), T(3), T(4), T(5)});
  const std::vector<T> x = {T(1), T(2), T(3)};
  const std::vector<T> y = sparse::cpu_spmv(matrix, x);
  const std::vector<T> expected = {T(5), T(6), T(19)};
  const T atol = std::is_same_v<T, float> ? T(1e-6) : T(1e-12);
  const auto report = sparse::compare_vectors(expected, y, atol, atol);
  CHECK_MSG(report.passed, sparse::format_error_report(report));
  sparse_test::pass();
}

template <typename T>
void check_empty_rows() {
  sparse_test::begin(std::string("empty_rows_") + sparse::precision_name<T>());
  sparse::CsrMatrix<T> matrix(4, 3, {0, 1, 1, 3, 3}, {2, 0, 1}, {T(5), T(1), T(2)});
  CHECK(matrix.has_empty_rows());
  CHECK(matrix.row_length(1) == 0);
  CHECK(matrix.row_length(3) == 0);
  const std::vector<T> y = sparse::cpu_spmv(matrix, {T(4), T(5), T(6)});
  const std::vector<T> expected = {T(30), T(0), T(14), T(0)};
  const T atol = std::is_same_v<T, float> ? T(1e-6) : T(1e-12);
  CHECK(sparse::compare_vectors(expected, y, atol, atol).passed);
  sparse_test::pass();
}

template <typename T>
void check_irregular_rows() {
  sparse_test::begin(std::string("irregular_rows_") + sparse::precision_name<T>());
  sparse::CsrMatrix<T> matrix(4, 5, {0, 1, 4, 5, 8}, {0, 0, 2, 4, 3, 1, 2, 4},
                              {T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8)});
  CHECK(matrix.row_length(0) == 1);
  CHECK(matrix.row_length(1) == 3);
  CHECK(matrix.row_length(2) == 1);
  CHECK(matrix.row_length(3) == 3);
  const std::vector<T> x = {T(1), T(1), T(1), T(1), T(1)};
  const std::vector<T> y = sparse::cpu_spmv(matrix, x);
  const std::vector<T> expected = {T(1), T(9), T(5), T(21)};
  const T atol = std::is_same_v<T, float> ? T(1e-6) : T(1e-12);
  CHECK(sparse::compare_vectors(expected, y, atol, atol).passed);
  sparse_test::pass();
}

template <typename T>
void check_rectangular() {
  sparse_test::begin(std::string("rectangular_") + sparse::precision_name<T>());
  sparse::CsrMatrix<T> matrix(2, 4, {0, 2, 4}, {0, 3, 1, 2}, {T(1), T(2), T(3), T(4)});
  const std::vector<T> y = sparse::cpu_spmv(matrix, {T(1), T(2), T(3), T(4)});
  const std::vector<T> expected = {T(9), T(18)};
  const T atol = std::is_same_v<T, float> ? T(1e-6) : T(1e-12);
  CHECK(sparse::compare_vectors(expected, y, atol, atol).passed);
  sparse_test::pass();
}

template <typename T>
void check_unsorted_columns() {
  sparse_test::begin(std::string("unsorted_columns_") + sparse::precision_name<T>());
  sparse::CsrMatrix<T> matrix(2, 3, {0, 2, 3}, {2, 0, 1}, {T(4), T(1), T(5)});
  CHECK(!matrix.columns_sorted());
  const std::vector<T> y = sparse::cpu_spmv(matrix, {T(1), T(2), T(3)});
  const std::vector<T> expected = {T(13), T(10)};
  const T atol = std::is_same_v<T, float> ? T(1e-6) : T(1e-12);
  CHECK(sparse::compare_vectors(expected, y, atol, atol).passed);
  sparse_test::pass();
}

template <typename T>
void check_random_matches_dense() {
  sparse_test::begin(std::string("random_deterministic_") + sparse::precision_name<T>());
  const auto matrix = sparse::random_csr<T>(37, 29, 0, 9, 20261221u);
  const auto x = sparse::deterministic_vector<T>(29, 7u);
  const auto y_cpu = sparse::cpu_spmv(matrix, x);
  const auto y_dense = sparse::dense_spmv(matrix, x);
  const T atol = std::is_same_v<T, float> ? T(2e-5) : T(1e-12);
  const T rtol = std::is_same_v<T, float> ? T(2e-5) : T(1e-12);
  const auto report = sparse::compare_vectors(y_dense, y_cpu, atol, rtol);
  CHECK_MSG(report.passed, sparse::format_error_report(report));
  CHECK(matrix.has_empty_rows() || matrix.nrows() > 0);
  sparse_test::pass();
}

void check_invalid_csr() {
  sparse_test::begin("invalid_csr_inputs");
  EXPECT_THROW(sparse::CsrMatrix<double>(2, 2, {0, 1}, {0, 1}, {1.0, 1.0}));
  EXPECT_THROW(sparse::CsrMatrix<double>(2, 2, {1, 1, 2}, {0, 1}, {1.0, 1.0}));
  EXPECT_THROW(sparse::CsrMatrix<double>(2, 2, {0, 2, 1}, {0, 1}, {1.0, 1.0}));
  EXPECT_THROW(sparse::CsrMatrix<double>(2, 2, {0, 1, 1}, {0, 1}, {1.0, 1.0}));
  EXPECT_THROW(sparse::CsrMatrix<double>(1, 2, {0, 1}, {2}, {1.0}));
  EXPECT_THROW(sparse::CsrMatrix<double>(1, 2, {0, 1}, {-1}, {1.0}));
  EXPECT_THROW(sparse::CsrMatrix<double>(-1, 2, {0}, {}, {}));
  EXPECT_THROW(sparse::CsrMatrix<double>(1, 1, {0, 1}, {0, 0}, {1.0}));
  sparse::CsrMatrix<double> ok(1, 1, {0, 1}, {0}, {1.0});
  EXPECT_THROW(sparse::cpu_spmv(ok, std::vector<double>{1.0, 2.0}));
  sparse_test::pass();
}

void check_empty_and_zero_dimensions() {
  sparse_test::begin("empty_and_zero_dimensions");
  sparse::CsrMatrix<double> empty;
  CHECK(empty.nrows() == 0);
  CHECK(empty.nnz() == 0);
  const auto y0 = sparse::cpu_spmv(empty, std::vector<double>{});
  CHECK(y0.empty());

  sparse::CsrMatrix<double> zero_cols(3, 0, {0, 0, 0, 0}, {}, {});
  const auto y = sparse::cpu_spmv(zero_cols, std::vector<double>{});
  CHECK(y.size() == 3);
  CHECK(y[0] == 0.0 && y[1] == 0.0 && y[2] == 0.0);

  sparse::CsrMatrix<double> zero_rows(0, 4, {0}, {}, {});
  const auto y_rows = sparse::cpu_spmv(zero_rows, std::vector<double>{1, 2, 3, 4});
  CHECK(y_rows.empty());
  sparse_test::pass();
}

void check_matrix_market() {
  sparse_test::begin("matrix_market_loader");
  const auto general = sparse::load_matrix_market(data_path("tiny_general_3x3.mtx"));
  CHECK(general.nrows() == 3);
  CHECK(general.ncols() == 3);
  CHECK(general.nnz() == 5);
  const auto y = sparse::cpu_spmv(general, std::vector<double>{1.0, 1.0, 1.0});
  CHECK(sparse::compare_vectors(std::vector<double>{3.0, 3.0, 9.0}, y, 1e-12, 1e-12).passed);

  const auto symmetric = sparse::load_matrix_market(data_path("tiny_symmetric_3x3.mtx"));
  CHECK(symmetric.nnz() == 4);  // off-diagonal expanded
  const auto ys = sparse::cpu_spmv(symmetric, std::vector<double>{1.0, 1.0, 1.0});
  CHECK(sparse::compare_vectors(std::vector<double>{3.0, -1.0, 2.0}, ys, 1e-12, 1e-12).passed);

  const auto rect = sparse::load_matrix_market_as<float>(data_path("tiny_rectangular_2x4.mtx"));
  CHECK(rect.nrows() == 2);
  CHECK(rect.ncols() == 4);
  const auto yr = sparse::cpu_spmv(rect, std::vector<float>{1, 1, 1, 1});
  CHECK(sparse::compare_vectors(std::vector<float>{3.f, 7.f}, yr, 1e-6f, 1e-6f).passed);

  const auto empty = sparse::load_matrix_market(data_path("empty_row.mtx"));
  CHECK(empty.has_empty_rows());
  const auto ye = sparse::cpu_spmv(empty, std::vector<double>{2.0, 3.0, 4.0});
  CHECK(sparse::compare_vectors(std::vector<double>{2.0, 0.0, 15.0}, ye, 1e-12, 1e-12).passed);

  EXPECT_THROW(sparse::load_matrix_market(data_path("invalid_index.mtx")));
  EXPECT_THROW(sparse::load_matrix_market(data_path("does_not_exist.mtx")));
  sparse_test::pass();
}

void check_generators() {
  sparse_test::begin("deterministic_generators");
  const auto identity = sparse::identity_matrix<double>(5);
  CHECK(identity.nnz() == 5);
  const auto y_id = sparse::cpu_spmv(identity, std::vector<double>{1, 2, 3, 4, 5});
  CHECK(sparse::compare_vectors(std::vector<double>{1, 2, 3, 4, 5}, y_id, 0.0, 0.0).passed);

  const auto poisson = sparse::poisson_2d<double>(4);
  CHECK(poisson.nrows() == 16);
  CHECK(poisson.ncols() == 16);
  CHECK(poisson.nnz() == 5 * 16 - 4 * 4);
  CHECK(poisson.columns_sorted());
  EXPECT_THROW(sparse::poisson_2d<double>(46341));
  EXPECT_THROW(sparse::poisson_2d<double>(30000));

  const auto a = sparse::random_csr<double>(20, 15, 0, 6, 99u);
  const auto b = sparse::random_csr<double>(20, 15, 0, 6, 99u);
  CHECK(a.nnz() == b.nnz());
  CHECK(a.col_indices() == b.col_indices());
  CHECK(a.values() == b.values());

  const auto band = sparse::rectangular_banded<double>(5, 9, 1);
  CHECK(band.nrows() == 5);
  CHECK(band.ncols() == 9);
  sparse_test::pass();
}

void check_row_magnitude_relative_error() {
  sparse_test::begin("row_magnitude_relative_error");
  // y = x0 - x1 can cancel, so |reference| is not a useful relative scale.
  sparse::CsrMatrix<double> matrix(1, 2, {0, 2}, {0, 1}, {1.0, -1.0});
  const std::vector<double> x = {1.0, 1.0};
  const std::vector<double> reference = sparse::cpu_spmv(matrix, x);
  CHECK(reference[0] == 0.0);
  const std::vector<double> candidate = {1.0e-8};
  const auto report = sparse::compare_spmv(matrix, x, reference, candidate, 0.0, 1.0);
  CHECK(report.max_abs == 1.0e-8);
  CHECK(std::abs(report.max_rel - 5.0e-9) <= 1.0e-20);
  CHECK(report.passed);
  sparse_test::pass();
}

void check_timing_summary() {
  sparse_test::begin("timing_summary_median_and_variability");
  const auto stats = sparse::summarize_timings({1.0, 2.0, 3.0, 4.0, 100.0});
  CHECK(stats.samples == 5);
  CHECK(stats.median_ms == 3.0);
  CHECK(stats.min_ms == 1.0);
  CHECK(stats.max_ms == 100.0);
  CHECK(stats.mean_ms == 22.0);
  CHECK(stats.stddev_ms > 0.0);
  sparse_test::pass();
}

void check_bcsstk14_cpu() {
  sparse_test::begin("bcsstk14_cpu_reference");
  const std::string path = std::string(SPARSE_MATRIX_DIR) + "/bcsstk14.mtx";
  std::ifstream probe(path);
  CHECK_MSG(static_cast<bool>(probe), "BCSSTK14 matrix file is required: " + path);
  if (!probe) {
    return;
  }
  const auto matrix = sparse::load_matrix_market(path);
  CHECK(matrix.nrows() == 1806);
  CHECK(matrix.ncols() == 1806);
  CHECK(matrix.nnz() == 63454);
  const auto x = sparse::deterministic_vector<double>(matrix.ncols(), 20261221u);
  const auto y_cpu = sparse::cpu_spmv(matrix, x);
  const auto y_dense = sparse::dense_spmv(matrix, x);
  sparse::require_spmv_close(matrix, x, y_cpu, y_dense, "bcsstk14 cpu vs dense walk");
  const auto report = sparse::verify_against_cpu(sparse::Backend::Cpu, matrix, x);
  CHECK(report.checked);
  CHECK(report.passed);
  sparse_test::pass();
}

void check_cpu_backend_dispatch() {
  sparse_test::begin("cpu_backend_dispatch");
  CHECK(sparse::backend_available(sparse::Backend::Cpu));
  const auto matrix = sparse::identity_matrix<double>(3);
  std::vector<double> y;
  sparse::spmv(sparse::Backend::Cpu, matrix, std::vector<double>{7, 8, 9}, y);
  CHECK(sparse::compare_vectors(std::vector<double>{7, 8, 9}, y, 0.0, 0.0).passed);
  if (!sparse::backend_available(sparse::Backend::Cusparse)) {
    CHECK(!sparse::backend_available(sparse::Backend::CudaWarpPerRow));
    EXPECT_THROW(sparse::spmv(sparse::Backend::Cusparse, matrix, std::vector<double>{1, 1, 1}, y));
  }
  sparse_test::pass();
}

}  // namespace

int main() {
  try {
    check_known_product<float>();
    check_known_product<double>();
    check_empty_rows<float>();
    check_empty_rows<double>();
    check_irregular_rows<float>();
    check_irregular_rows<double>();
    check_rectangular<float>();
    check_rectangular<double>();
    check_unsorted_columns<float>();
    check_unsorted_columns<double>();
    check_random_matches_dense<float>();
    check_random_matches_dense<double>();
    check_invalid_csr();
    check_empty_and_zero_dimensions();
    check_matrix_market();
    check_generators();
    check_row_magnitude_relative_error();
    check_timing_summary();
    check_bcsstk14_cpu();
    check_cpu_backend_dispatch();
  } catch (const std::exception& ex) {
    sparse_test::fail(std::string("unhandled exception: ") + ex.what());
  }

  std::cout << "CPU tests: " << sparse_test::ctx().checks << " checks, "
            << sparse_test::ctx().failures << " failures\n";
  return sparse_test::ctx().failures == 0 ? 0 : 1;
}

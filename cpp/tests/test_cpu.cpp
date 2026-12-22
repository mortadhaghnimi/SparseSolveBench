#include "check.hpp"
#include "gpu_benchmark.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/cpu_compute.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"
#include "sparse/matrix_stats.hpp"
#include "sparse/sha256.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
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
  EXPECT_THROW(sparse::load_matrix_market(data_path("missing_banner.mtx")));
  EXPECT_THROW(sparse::load_matrix_market(data_path("truncated.mtx")));

  const auto duplicates = sparse::load_matrix_market(data_path("duplicate_entries.mtx"));
  CHECK(duplicates.nnz() == 2);
  const auto yd = sparse::cpu_spmv(duplicates, std::vector<double>{1.0, 1.0});
  CHECK(sparse::compare_vectors(std::vector<double>{4.0, 4.0}, yd, 1e-12, 1e-12).passed);

  const auto unsymmetric = sparse::load_matrix_market(data_path("tiny_unsymmetric_4x4.mtx"));
  CHECK(unsymmetric.nrows() == 4);
  CHECK(unsymmetric.nnz() == 6);
  const auto yu = sparse::cpu_spmv(unsymmetric, std::vector<double>{1.0, 1.0, 1.0, 1.0});
  CHECK(sparse::compare_vectors(std::vector<double>{3.0, 3.0, 9.0, 6.0}, yu, 1e-12, 1e-12)
            .passed);

  const auto skewed = sparse::load_matrix_market(data_path("tiny_skewed_rows.mtx"));
  const auto skewed_stats = sparse::characterize_csr(skewed);
  CHECK(skewed_stats.max_nnz_per_row == 6);
  CHECK(skewed_stats.empty_row_fraction > 0.0);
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
  EXPECT_THROW(sparse::poisson_2d<double>(std::numeric_limits<sparse::Index>::max()));

  const auto a = sparse::random_csr<double>(20, 15, 0, 6, 99u);
  const auto b = sparse::random_csr<double>(20, 15, 0, 6, 99u);
  CHECK(a.nnz() == b.nnz());
  CHECK(a.col_indices() == b.col_indices());
  CHECK(a.values() == b.values());

  const auto band = sparse::rectangular_banded<double>(5, 9, 1);
  CHECK(band.nrows() == 5);
  CHECK(band.ncols() == 9);

  const auto skewed_a = sparse::skewed_csr<double>(16, 32, 4, 12, 3, 11u);
  const auto skewed_b = sparse::skewed_csr<double>(16, 32, 4, 12, 3, 11u);
  CHECK(skewed_a.nnz() == skewed_b.nnz());
  CHECK(skewed_a.col_indices() == skewed_b.col_indices());
  CHECK(skewed_a.row_length(0) == 12);
  CHECK(skewed_a.row_length(3) == 4);
  EXPECT_THROW(sparse::skewed_csr<double>(8, 8, 2, 4, 9, 1u));

  const auto long_rows = sparse::long_row_csr<double>(6, 20, 10, 5u);
  CHECK(long_rows.nrows() == 6);
  CHECK(long_rows.row_length(0) == 10);
  CHECK(long_rows.row_length(5) == 10);
  sparse_test::pass();
}

void check_sha256_and_fingerprint() {
  sparse_test::begin("sha256_and_csr_fingerprint");
  CHECK(sparse::sha256_hex(std::string("abc")) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const std::string path = std::string(SPARSE_MATRIX_DIR) + "/bcsstk14.mtx";
  CHECK(sparse::sha256_file(path) ==
        "68e263d540c7be28aa9345387118e47201a6b935d3443fb98d0a8cac7731efaa");
  const auto matrix = sparse::poisson_2d<double>(4);
  const auto again = sparse::poisson_2d<double>(4);
  CHECK(sparse::csr_fingerprint(matrix) == sparse::csr_fingerprint(again));
  CHECK(sparse::csr_fingerprint(matrix) != sparse::csr_fingerprint(sparse::poisson_2d<float>(4)));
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

template <typename T>
void check_compute_matches_reference(const sparse::CsrMatrix<T>& matrix,
                                     const std::vector<T>& x, const std::string& label) {
  const auto y_ref = sparse::cpu_spmv(matrix, x);
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);
  std::vector<T> y_serial;
  sparse::cpu_spmv_compute(sparse::CpuComputeKind::Serial, matrix, x, y_serial);
  sparse::require_spmv_close(matrix, x, y_ref, y_serial, label + " serial");
  if (sparse::openmp_compiled()) {
    std::vector<T> y_omp;
    sparse::cpu_spmv_compute(sparse::CpuComputeKind::OpenMP, matrix, x, y_omp);
    sparse::require_spmv_close(matrix, x, y_ref, y_omp, label + " openmp");
  }
}

template <typename T>
void check_optimized_cpu_paths() {
  sparse_test::begin(std::string("optimized_cpu_") + sparse::precision_name<T>());
  sparse::CsrMatrix<T> known(3, 3, {0, 2, 3, 5}, {0, 2, 1, 0, 2},
                             {T(2), T(1), T(3), T(4), T(5)});
  check_compute_matches_reference(known, {T(1), T(2), T(3)}, "known");

  sparse::CsrMatrix<T> empty_rows(4, 3, {0, 1, 1, 3, 3}, {2, 0, 1}, {T(5), T(1), T(2)});
  check_compute_matches_reference(empty_rows, {T(4), T(5), T(6)}, "empty_rows");

  sparse::CsrMatrix<T> rect(2, 4, {0, 2, 4}, {0, 3, 1, 2}, {T(1), T(2), T(3), T(4)});
  check_compute_matches_reference(rect, {T(1), T(2), T(3), T(4)}, "rectangular");

  sparse::CsrMatrix<T> irregular(4, 5, {0, 1, 4, 5, 8}, {0, 0, 2, 4, 3, 1, 2, 4},
                                 {T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8)});
  check_compute_matches_reference(irregular, {T(1), T(1), T(1), T(1), T(1)}, "irregular");

  const auto random = sparse::random_csr<T>(32, 24, 0, 9, 7u);
  const auto xr = sparse::deterministic_vector<T>(24, 11u);
  check_compute_matches_reference(random, xr, "random");

  const std::string path = std::string(SPARSE_MATRIX_DIR) + "/bcsstk14.mtx";
  std::ifstream probe(path);
  CHECK_MSG(static_cast<bool>(probe), "BCSSTK14 matrix file is required: " + path);
  if (probe) {
    const auto bcsstk14 = sparse::load_matrix_market_as<T>(path);
    const auto xb = sparse::deterministic_vector<T>(bcsstk14.ncols(), 20261221u);
    check_compute_matches_reference(bcsstk14, xb, "bcsstk14");
  }
  sparse_test::pass();
}

void check_aliasing_and_nonfinite() {
  sparse_test::begin("aliasing_and_nonfinite");
  sparse::CsrMatrix<double> matrix(1, 1, {0, 1}, {0}, {1.0});
  std::vector<double> xy = {3.0};
  EXPECT_THROW(sparse::cpu_spmv(matrix, xy, xy));
  sparse::CsrMatrix<double> nan_matrix(1, 1, {0, 1}, {0},
                                       {std::numeric_limits<double>::quiet_NaN()});
  const auto y_nan = sparse::cpu_spmv(nan_matrix, std::vector<double>{1.0});
  const auto report =
      sparse::compare_spmv(nan_matrix, std::vector<double>{1.0}, y_nan, y_nan, 0.0, 0.0);
  CHECK(!report.passed);
  sparse::CsrMatrix<double> inf_matrix(1, 1, {0, 1}, {0},
                                       {std::numeric_limits<double>::infinity()});
  const auto y_inf = sparse::cpu_spmv(inf_matrix, std::vector<double>{1.0});
  const auto inf_report =
      sparse::compare_spmv(inf_matrix, std::vector<double>{1.0}, y_inf, y_inf, 0.0, 0.0);
  CHECK(!inf_report.passed);
  sparse_test::pass();
}

void check_matrix_stats_and_adaptive() {
  sparse_test::begin("matrix_stats_and_adaptive");
  const auto poisson = sparse::poisson_2d<double>(8);
  const auto stats = sparse::characterize_csr(poisson);
  CHECK(stats.nrows == 64);
  CHECK(stats.max_nnz_per_row == 5);
  CHECK(stats.min_nnz_per_row >= 3);
  CHECK(stats.empty_row_fraction == 0.0);
  CHECK(stats.rows_len_1_to_8 == 64);
  CHECK(sparse::select_adaptive_backend(stats) == sparse::Backend::CudaShortRows);

  sparse::CsrMatrix<double> empty_rows(4, 3, {0, 1, 1, 3, 3}, {2, 0, 1}, {5, 1, 2});
  const auto empty_stats = sparse::characterize_csr(empty_rows);
  CHECK(empty_stats.empty_row_fraction == 0.5);

  const std::string bcsstk14_path = std::string(SPARSE_MATRIX_DIR) + "/bcsstk14.mtx";
  std::ifstream bcsstk14_probe(bcsstk14_path);
  CHECK_MSG(static_cast<bool>(bcsstk14_probe), "BCSSTK14 matrix file is required: " + bcsstk14_path);
  if (bcsstk14_probe) {
    const auto bcsstk14 = sparse::load_matrix_market(bcsstk14_path);
    const auto bcsstk14_stats = sparse::characterize_csr(bcsstk14);
    CHECK(bcsstk14_stats.max_nnz_per_row == 48);
    CHECK(bcsstk14_stats.mean_nnz_per_row >= 32.0);
    CHECK(sparse::select_adaptive_backend(bcsstk14_stats) == sparse::Backend::CudaWarpPerRow);
  }

  const auto medium = sparse::random_csr<double>(64, 64, 12, 16, 3u);
  const auto medium_stats = sparse::characterize_csr(medium);
  CHECK(medium_stats.max_nnz_per_row > 8);
  CHECK(medium_stats.mean_nnz_per_row < 32.0);
  CHECK(sparse::select_adaptive_backend(medium_stats) == sparse::Backend::CudaThreadPerRow);

  const auto long_rows = sparse::long_row_csr<double>(8, 64, 40, 9u);
  const auto long_stats = sparse::characterize_csr(long_rows);
  CHECK(long_stats.mean_nnz_per_row >= 32.0);
  CHECK(sparse::select_adaptive_backend(long_stats) == sparse::Backend::CudaWarpPerRow);
  sparse_test::pass();
}

void check_edge_shapes_and_duplicates() {
  sparse_test::begin("edge_shapes_and_duplicates");
  sparse::CsrMatrix<double> single_row(1, 4, {0, 2}, {1, 3}, {2.0, 3.0});
  const auto y_row = sparse::cpu_spmv(single_row, std::vector<double>{1.0, 2.0, 3.0, 4.0});
  CHECK(y_row.size() == 1);
  CHECK(y_row[0] == 16.0);

  sparse::CsrMatrix<double> single_col(3, 1, {0, 1, 1, 2}, {0, 0}, {5.0, 7.0});
  const auto y_col = sparse::cpu_spmv(single_col, std::vector<double>{2.0});
  CHECK(sparse::compare_vectors(std::vector<double>{10.0, 0.0, 14.0}, y_col, 0.0, 0.0).passed);

  std::vector<sparse::Index> offsets = {0, 64};
  std::vector<sparse::Index> cols(64);
  std::vector<double> vals(64, 1.0);
  for (int i = 0; i < 64; ++i) {
    cols[static_cast<std::size_t>(i)] = i;
  }
  sparse::CsrMatrix<double> long_row(1, 64, offsets, cols, vals);
  const auto x_long = sparse::deterministic_vector<double>(64, 5u);
  const auto y_long = sparse::cpu_spmv(long_row, x_long);
  double expected = 0.0;
  for (double v : x_long) {
    expected += v;
  }
  CHECK(std::abs(y_long[0] - expected) <= 1e-12);

  sparse::CsrMatrix<double> many_empty(8, 2, {0, 1, 1, 1, 1, 2, 2, 2, 2}, {0, 1}, {1.0, 2.0});
  CHECK(many_empty.has_empty_rows());
  check_compute_matches_reference(many_empty, {3.0, 4.0}, "many_empty");

  sparse::CsrMatrix<double> dup(1, 2, {0, 3}, {0, 0, 1}, {1.0, 2.0, 3.0});
  const auto y_dup = sparse::cpu_spmv(dup, std::vector<double>{4.0, 5.0});
  CHECK(y_dup[0] == 27.0);
  check_compute_matches_reference(single_row, {1.0, 2.0, 3.0, 4.0}, "single_row");
  check_compute_matches_reference(long_row, x_long, "long_row");
  sparse_test::pass();
}

void check_openmp_thread_option() {
  sparse_test::begin("openmp_thread_option");
  EXPECT_THROW(sparse::set_cpu_thread_count(0));
  if (sparse::openmp_compiled()) {
    sparse::set_cpu_thread_count(1);
    CHECK(sparse::openmp_max_threads() >= 1);
  } else {
    EXPECT_THROW(sparse::set_cpu_thread_count(2));
  }
  sparse::Backend parsed = sparse::Backend::Cpu;
  CHECK(!sparse::backend_from_string("not_a_backend", &parsed));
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
    check_sha256_and_fingerprint();
    check_row_magnitude_relative_error();
    check_timing_summary();
    check_bcsstk14_cpu();
    check_optimized_cpu_paths<float>();
    check_optimized_cpu_paths<double>();
    check_aliasing_and_nonfinite();
    check_matrix_stats_and_adaptive();
    check_edge_shapes_and_duplicates();
    check_openmp_thread_option();
    check_cpu_backend_dispatch();
  } catch (const std::exception& ex) {
    sparse_test::fail(std::string("unhandled exception: ") + ex.what());
  }

  std::cout << "CPU tests: " << sparse_test::ctx().checks << " checks, "
            << sparse_test::ctx().failures << " failures\n";
  return sparse_test::ctx().failures == 0 ? 0 : 1;
}

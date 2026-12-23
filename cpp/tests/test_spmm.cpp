#include "check.hpp"
#include "sparse/compare.hpp"
#include "sparse/compare_spmm.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/cpu_spmm_compute.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"

#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using sparse::Index;

template <typename T>
std::vector<T> dense_features(Index ncols, Index width, unsigned seed) {
  std::vector<T> values(static_cast<std::size_t>(ncols) * static_cast<std::size_t>(width));
  unsigned state = seed;
  for (std::size_t i = 0; i < values.size(); ++i) {
    state = state * 1664525u + 1013904223u;
    values[i] = static_cast<T>((state % 1000u) / 1000.0);
  }
  return values;
}

template <typename T>
void check_cpu_spmm_matches_repeated_spmv() {
  sparse_test::begin(std::string("cpu_spmm_matches_spmv_") + sparse::precision_name<T>());
  sparse::CsrMatrix<T> matrix(
      3, 3, {0, 2, 3, 5}, {0, 2, 1, 0, 2}, {T(2), T(1), T(3), T(4), T(5)});
  const Index width = 3;
  const auto dense_b = dense_features<T>(matrix.ncols(), width, 11u);
  const auto dense_c = sparse::cpu_spmm(matrix, dense_b, width);
  for (Index f = 0; f < width; ++f) {
    std::vector<T> x(static_cast<std::size_t>(matrix.ncols()));
    for (Index i = 0; i < matrix.ncols(); ++i) {
      x[static_cast<std::size_t>(i)] =
          dense_b[static_cast<std::size_t>(i) * static_cast<std::size_t>(width) +
                  static_cast<std::size_t>(f)];
    }
    const auto y = sparse::cpu_spmv(matrix, x);
    for (Index i = 0; i < matrix.nrows(); ++i) {
      const T got = dense_c[static_cast<std::size_t>(i) * static_cast<std::size_t>(width) +
                            static_cast<std::size_t>(f)];
      CHECK(sparse_test::nearly_equal(got, y[static_cast<std::size_t>(i)],
                                      std::is_same_v<T, float> ? T(1e-5) : T(1e-12),
                                      std::is_same_v<T, float> ? T(1e-5) : T(1e-12)));
    }
  }
  sparse_test::pass();
}

template <typename T>
void check_cpu_spmm_compute_matches_reference() {
  sparse_test::begin(std::string("cpu_spmm_compute_") + sparse::precision_name<T>());
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);
  const auto random = sparse::random_csr<T>(40, 28, 0, 9, 77u);
  const auto skewed = sparse::skewed_csr<T>(200, 180, 1, 160, 2, 5u);
  const sparse::CsrMatrix<T> zero_rows(0, 3, {0}, {}, {});
  const sparse::CsrMatrix<T> zero_nnz(2, 2, {0, 0, 0}, {}, {});
  for (const auto* matrix : {&random, &skewed, &zero_rows, &zero_nnz}) {
    for (Index width : {1, 7, 32}) {
      const auto b = dense_features<T>(matrix->ncols(), width, 19u);
      const auto ref = sparse::cpu_spmm(*matrix, b, width);
      std::vector<T> c(3, T(99));  // stale contents and the wrong size
      sparse::cpu_spmm_compute(*matrix, b, width, c);
      CHECK(sparse::compare_spmm(*matrix, b, width, ref, c, atol, rtol).passed);
    }
  }
  auto aliased = dense_features<T>(random.ncols(), 2, 3u);
  EXPECT_THROW(sparse::cpu_spmm_compute(random, aliased, 2, aliased));
  std::vector<T> out;
  EXPECT_THROW(sparse::cpu_spmm_compute(random, aliased, 3, out));
  sparse_test::pass();
}

template <typename T>
void check_cpu_spmm_edges() {
  sparse_test::begin(std::string("cpu_spmm_edges_") + sparse::precision_name<T>());
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);

  sparse::CsrMatrix<T> rect(2, 4, {0, 2, 4}, {0, 3, 1, 2}, {T(1), T(2), T(3), T(4)});
  for (sparse::Index width : {1, 8, 16, 32, 64, 128}) {
    const auto b = dense_features<T>(rect.ncols(), width, 21u + static_cast<unsigned>(width));
    const auto c = sparse::cpu_spmm(rect, b, width);
    const auto again = sparse::cpu_spmm(rect, b, width);
    CHECK(sparse::compare_spmm(rect, b, width, c, again, atol, rtol).passed);
  }

  sparse::CsrMatrix<T> empty_rows(4, 3, {0, 1, 1, 3, 3}, {2, 0, 1}, {T(5), T(1), T(2)});
  const auto b_empty = dense_features<T>(3, 8, 7u);
  const auto c_empty = sparse::cpu_spmm(empty_rows, b_empty, 8);
  for (sparse::Index f = 0; f < 8; ++f) {
    CHECK(c_empty[1 * 8 + f] == T(0));
    CHECK(c_empty[3 * 8 + f] == T(0));
  }

  sparse::CsrMatrix<T> zero(3, 3, {0, 0, 0, 0}, {}, {});
  const auto b_zero = dense_features<T>(3, 4, 3u);
  const auto c_zero = sparse::cpu_spmm(zero, b_zero, 4);
  for (T value : c_zero) {
    CHECK(value == T(0));
  }

  sparse::CsrMatrix<T> dup(2, 2, {0, 2, 3}, {0, 0, 1}, {T(1), T(2), T(4)});
  const auto b_dup = dense_features<T>(2, 2, 5u);
  const auto c_dup = sparse::cpu_spmm(dup, b_dup, 2);
  CHECK(sparse_test::nearly_equal(c_dup[0], T(3) * b_dup[0],
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12),
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12)));
  CHECK(sparse_test::nearly_equal(c_dup[1], T(3) * b_dup[1],
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12),
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12)));
  CHECK(sparse_test::nearly_equal(c_dup[2], T(4) * b_dup[2],
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12),
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12)));
  CHECK(sparse_test::nearly_equal(c_dup[3], T(4) * b_dup[3],
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12),
                                  std::is_same_v<T, float> ? T(1e-5) : T(1e-12)));

  const auto skewed = sparse::skewed_csr<T>(16, 20, 3, 12, 3, 17u);
  const auto b_skew = dense_features<T>(skewed.ncols(), 16, 99u);
  const auto c_skew = sparse::cpu_spmm(skewed, b_skew, 16);
  CHECK(c_skew.size() == static_cast<std::size_t>(skewed.nrows()) * 16);

  sparse::CsrMatrix<T> zero_rows(0, 3, {0}, {}, {});
  const auto b_zero_rows = dense_features<T>(3, 2, 8u);
  const auto c_zero_rows = sparse::cpu_spmm(zero_rows, b_zero_rows, 2);
  CHECK(c_zero_rows.empty());

  const Index width = 3;
  const Index ldb = 5;
  const Index ldc = 4;
  const auto packed = dense_features<T>(rect.ncols(), width, 31u);
  std::vector<T> padded_b(static_cast<std::size_t>(rect.ncols()) * static_cast<std::size_t>(ldb),
                          T(-7));
  for (Index i = 0; i < rect.ncols(); ++i) {
    for (Index f = 0; f < width; ++f) {
      padded_b[static_cast<std::size_t>(i) * static_cast<std::size_t>(ldb) +
               static_cast<std::size_t>(f)] =
          packed[static_cast<std::size_t>(i) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(f)];
    }
  }
  std::vector<T> padded_c(static_cast<std::size_t>(rect.nrows()) * static_cast<std::size_t>(ldc),
                          T(-9));
  sparse::cpu_spmm(rect, padded_b.data(), width, ldb, padded_c.data(), ldc);
  const auto packed_c = sparse::cpu_spmm(rect, packed, width);
  for (Index i = 0; i < rect.nrows(); ++i) {
    for (Index f = 0; f < width; ++f) {
      CHECK(sparse_test::nearly_equal(
          padded_c[static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc) +
                   static_cast<std::size_t>(f)],
          packed_c[static_cast<std::size_t>(i) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(f)],
          std::is_same_v<T, float> ? T(1e-5) : T(1e-12),
          std::is_same_v<T, float> ? T(1e-5) : T(1e-12)));
    }
    CHECK(padded_c[static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc) + 3] == T(-9));
  }

  std::vector<T> aliased = packed;
  EXPECT_THROW(sparse::cpu_spmm(rect, aliased.data(), width, width, aliased.data(), width));
  EXPECT_THROW(sparse::cpu_spmm(rect, packed.data(), width, width - 1, padded_c.data(), ldc));
  EXPECT_THROW(sparse::cpu_spmm(rect, packed.data(), width, ldb, padded_c.data(), width - 1));
  EXPECT_THROW(sparse::cpu_spmm(rect, b_empty, 0));
  EXPECT_THROW(sparse::cpu_spmm(rect, b_empty, -1));
  sparse_test::pass();
}

}  // namespace

int main() {
  try {
    check_cpu_spmm_matches_repeated_spmv<float>();
    check_cpu_spmm_matches_repeated_spmv<double>();
    check_cpu_spmm_edges<float>();
    check_cpu_spmm_compute_matches_reference<float>();
    check_cpu_spmm_edges<double>();
    check_cpu_spmm_compute_matches_reference<double>();
  } catch (const std::exception& ex) {
    sparse_test::fail(std::string("unhandled exception: ") + ex.what());
  }
  std::cout << "CPU SpMM tests: " << sparse_test::ctx().checks << " checks, "
            << sparse_test::ctx().failures << " failures\n";
  return sparse_test::ctx().failures == 0 ? 0 : 1;
}

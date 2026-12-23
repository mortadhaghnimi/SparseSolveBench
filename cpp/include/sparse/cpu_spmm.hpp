#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/types.hpp"

#include <cstddef>
#include <type_traits>
#include <vector>

namespace sparse {

// CSR SpMM: C = A * B.
// B is ncols x width, row-major, leading dimension ldb >= width.
// C is nrows x width, row-major, leading dimension ldc >= width.
// Empty rows produce a zero output row. width == 0 is rejected.

inline void validate_spmm_layout(Index ncols, Index nrows, Index width, Index ldb,
                                 Index ldc) {
  if (width < 1) {
    throw SparseError("SpMM width must be >= 1");
  }
  if (ldb < width) {
    throw SparseError("SpMM ldb must be >= width");
  }
  if (ldc < width) {
    throw SparseError("SpMM ldc must be >= width");
  }
  if (ncols < 0 || nrows < 0) {
    throw SparseError("SpMM dimensions must be nonnegative");
  }
}

template <typename T>
void cpu_spmm(const CsrMatrix<T>& matrix, const T* dense_b, Index width, Index ldb, T* dense_c,
              Index ldc) {
  matrix.validate();
  validate_spmm_layout(matrix.ncols(), matrix.nrows(), width, ldb, ldc);
  if (dense_b == nullptr && matrix.ncols() > 0) {
    throw SparseError("cpu_spmm: B pointer is null");
  }
  if (dense_c == nullptr && matrix.nrows() > 0) {
    throw SparseError("cpu_spmm: C pointer is null");
  }
  if (dense_b != nullptr && dense_c != nullptr && dense_b == dense_c) {
    throw SparseError("cpu_spmm: aliased B and C buffers are unsupported");
  }

  using Accumulator = std::conditional_t<std::is_same_v<T, float>, double, long double>;
  for (Index i = 0; i < matrix.nrows(); ++i) {
    for (Index f = 0; f < width; ++f) {
      dense_c[static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc) +
              static_cast<std::size_t>(f)] = T(0);
    }
    const Index start = matrix.row_offsets()[static_cast<std::size_t>(i)];
    const Index end = matrix.row_offsets()[static_cast<std::size_t>(i) + 1];
    for (Index f = 0; f < width; ++f) {
      Accumulator sum = Accumulator(0);
      for (Index k = start; k < end; ++k) {
        const Index col = matrix.col_indices()[static_cast<std::size_t>(k)];
        sum += static_cast<Accumulator>(matrix.values()[static_cast<std::size_t>(k)]) *
               static_cast<Accumulator>(
                   dense_b[static_cast<std::size_t>(col) * static_cast<std::size_t>(ldb) +
                           static_cast<std::size_t>(f)]);
      }
      dense_c[static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc) +
              static_cast<std::size_t>(f)] = static_cast<T>(sum);
    }
  }
}

template <typename T>
std::vector<T> cpu_spmm(const CsrMatrix<T>& matrix, const std::vector<T>& dense_b,
                        Index width) {
  validate_spmm_layout(matrix.ncols(), matrix.nrows(), width, width, width);
  if (dense_b.size() != static_cast<std::size_t>(matrix.ncols()) *
                            static_cast<std::size_t>(width)) {
    throw SparseError("cpu_spmm: B size must equal ncols * width");
  }
  std::vector<T> dense_c(static_cast<std::size_t>(matrix.nrows()) *
                         static_cast<std::size_t>(width));
  cpu_spmm(matrix, dense_b.data(), width, width, dense_c.data(), width);
  return dense_c;
}

}  // namespace sparse

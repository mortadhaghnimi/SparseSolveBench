#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"

#include <string>
#include <type_traits>
#include <vector>

namespace sparse {

template <typename T>
void cpu_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x, std::vector<T>& y) {
  matrix.validate();
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("cpu_spmv: x length must equal ncols");
  }
  if (!x.empty() && !y.empty() && x.data() == y.data()) {
    throw SparseError("cpu_spmv: aliased x and y buffers are unsupported");
  }
  y.assign(static_cast<std::size_t>(matrix.nrows()), T(0));

  using Accumulator = std::conditional_t<std::is_same_v<T, float>, double, long double>;
  const auto& row_offsets = matrix.row_offsets();
  const auto& col_indices = matrix.col_indices();
  const auto& values = matrix.values();

  for (Index i = 0; i < matrix.nrows(); ++i) {
    Accumulator sum = Accumulator(0);
    const Index start = row_offsets[static_cast<std::size_t>(i)];
    const Index end = row_offsets[static_cast<std::size_t>(i) + 1];
    for (Index k = start; k < end; ++k) {
      const Index col = col_indices[static_cast<std::size_t>(k)];
      sum += static_cast<Accumulator>(values[static_cast<std::size_t>(k)]) *
             static_cast<Accumulator>(x[static_cast<std::size_t>(col)]);
    }
    y[static_cast<std::size_t>(i)] = static_cast<T>(sum);
  }
}

template <typename T>
std::vector<T> cpu_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x) {
  std::vector<T> y;
  cpu_spmv(matrix, x, y);
  return y;
}

template <typename T>
std::vector<T> dense_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x) {
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("dense_spmv: x length must equal ncols");
  }
  std::vector<T> y(static_cast<std::size_t>(matrix.nrows()), T(0));
  for (Index i = 0; i < matrix.nrows(); ++i) {
    const Index start = matrix.row_offsets()[static_cast<std::size_t>(i)];
    const Index end = matrix.row_offsets()[static_cast<std::size_t>(i) + 1];
    for (Index k = start; k < end; ++k) {
      y[static_cast<std::size_t>(i)] +=
          matrix.values()[static_cast<std::size_t>(k)] *
          x[static_cast<std::size_t>(matrix.col_indices()[static_cast<std::size_t>(k)])];
    }
  }
  return y;
}

}  // namespace sparse

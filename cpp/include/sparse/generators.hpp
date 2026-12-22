#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace sparse {

template <typename T>
CsrMatrix<T> identity_matrix(Index n) {
  if (n < 0) {
    throw SparseError("identity_matrix: n must be nonnegative");
  }
  std::vector<Index> row_offsets(static_cast<std::size_t>(n) + 1);
  std::vector<Index> cols(static_cast<std::size_t>(n));
  std::vector<T> values(static_cast<std::size_t>(n), T(1));
  for (Index i = 0; i <= n; ++i) {
    row_offsets[static_cast<std::size_t>(i)] = i;
  }
  for (Index i = 0; i < n; ++i) {
    cols[static_cast<std::size_t>(i)] = i;
  }
  return CsrMatrix<T>(n, n, std::move(row_offsets), std::move(cols), std::move(values));
}

template <typename T>
CsrMatrix<T> diagonal_matrix(const std::vector<T>& diagonal) {
  const Index n = static_cast<Index>(diagonal.size());
  std::vector<Index> row_offsets(static_cast<std::size_t>(n) + 1);
  std::vector<Index> cols(static_cast<std::size_t>(n));
  for (Index i = 0; i <= n; ++i) {
    row_offsets[static_cast<std::size_t>(i)] = i;
  }
  for (Index i = 0; i < n; ++i) {
    cols[static_cast<std::size_t>(i)] = i;
  }
  return CsrMatrix<T>(n, n, std::move(row_offsets), std::move(cols), diagonal);
}

// Unscaled 5-point stencil on an n x n grid. Boundary rows have 3 or 4 nonzeros.
template <typename T>
CsrMatrix<T> poisson_2d(Index grid_n) {
  if (grid_n < 1) {
    throw SparseError("poisson_2d: grid_n must be >= 1");
  }
  const long long grid = static_cast<long long>(grid_n);
  const long long n64 = grid * grid;
  // Check n before computing 5*n so a huge grid cannot overflow the nnz product.
  if (n64 > static_cast<long long>(std::numeric_limits<Index>::max())) {
    throw SparseError("poisson_2d: grid_n is too large for 32-bit CSR dimensions");
  }
  // 5-point stencil: nnz = 5*n - 4*grid_n. n is already known to fit in Index.
  const long long nnz64 = 5 * n64 - 4 * grid;
  if (nnz64 > static_cast<long long>(std::numeric_limits<Index>::max())) {
    throw SparseError("poisson_2d: grid_n is too large for 32-bit CSR dimensions");
  }
  const Index n = static_cast<Index>(n64);
  std::vector<Index> rows;
  std::vector<Index> cols;
  std::vector<T> values;
  rows.reserve(static_cast<std::size_t>(nnz64));
  cols.reserve(static_cast<std::size_t>(nnz64));
  values.reserve(static_cast<std::size_t>(nnz64));

  auto add = [&](Index r, Index c, T v) {
    rows.push_back(r);
    cols.push_back(c);
    values.push_back(v);
  };

  for (Index i = 0; i < grid_n; ++i) {
    for (Index j = 0; j < grid_n; ++j) {
      const Index row = i * grid_n + j;
      if (i > 0) {
        add(row, row - grid_n, T(-1));
      }
      if (j > 0) {
        add(row, row - 1, T(-1));
      }
      add(row, row, T(4));
      if (j + 1 < grid_n) {
        add(row, row + 1, T(-1));
      }
      if (i + 1 < grid_n) {
        add(row, row + grid_n, T(-1));
      }
    }
  }
  return csr_from_coo(n, n, rows, cols, values, true);
}

template <typename T>
CsrMatrix<T> rectangular_banded(Index nrows, Index ncols, Index bandwidth) {
  if (nrows < 0 || ncols < 0 || bandwidth < 0) {
    throw SparseError("rectangular_banded: dimensions and bandwidth must be nonnegative");
  }
  std::vector<Index> rows;
  std::vector<Index> cols;
  std::vector<T> values;
  for (Index i = 0; i < nrows; ++i) {
    const Index center = (ncols == 0) ? 0 : (i % ncols);
    const Index start = std::max<Index>(0, center - bandwidth);
    const Index end = (ncols == 0) ? 0 : std::min<Index>(ncols - 1, center + bandwidth);
    for (Index j = start; ncols > 0 && j <= end; ++j) {
      rows.push_back(i);
      cols.push_back(j);
      values.push_back(T(1) + T(0.1) * static_cast<T>((i + j) % 7));
    }
  }
  return csr_from_coo(nrows, ncols, rows, cols, values, true);
}

// Deterministic irregular CSR matrix. Row lengths vary in [min_nnz, max_nnz].
// If min_nnz == 0, some rows may be empty.
template <typename T>
CsrMatrix<T> random_csr(Index nrows, Index ncols, Index min_nnz_per_row,
                        Index max_nnz_per_row, std::uint32_t seed) {
  if (nrows < 0 || ncols < 0) {
    throw SparseError("random_csr: dimensions must be nonnegative");
  }
  if (min_nnz_per_row < 0 || max_nnz_per_row < min_nnz_per_row) {
    throw SparseError("random_csr: invalid nnz-per-row range");
  }
  if (ncols == 0 && max_nnz_per_row > 0) {
    throw SparseError("random_csr: cannot place nonzeros in a matrix with ncols=0");
  }

  const Index max_allowed = ncols;
  const Index max_len = std::min(max_nnz_per_row, max_allowed);
  const Index min_len = std::min(min_nnz_per_row, max_len);

  std::mt19937 rng(seed);
  std::uniform_int_distribution<Index> length_dist(min_len, max_len);
  std::uniform_real_distribution<double> value_dist(-1.0, 1.0);

  std::vector<Index> rows;
  std::vector<Index> cols;
  std::vector<T> values;

  std::vector<Index> candidates(static_cast<std::size_t>(std::max(ncols, Index(0))));
  for (Index j = 0; j < ncols; ++j) {
    candidates[static_cast<std::size_t>(j)] = j;
  }

  for (Index i = 0; i < nrows; ++i) {
    const Index len = (ncols == 0) ? 0 : length_dist(rng);
    std::shuffle(candidates.begin(), candidates.end(), rng);
    std::vector<Index> chosen(candidates.begin(), candidates.begin() + len);
    std::sort(chosen.begin(), chosen.end());
    for (Index col : chosen) {
      rows.push_back(i);
      cols.push_back(col);
      T value = static_cast<T>(value_dist(rng));
      if (value == T(0)) {
        value = T(0.25);
      }
      values.push_back(value);
    }
  }
  return csr_from_coo(nrows, ncols, rows, cols, values, true);
}

// Deterministic skewed matrix: the first heavy_rows rows are long, the rest are short.
template <typename T>
CsrMatrix<T> skewed_csr(Index nrows, Index ncols, Index short_max_nnz, Index long_nnz,
                        Index heavy_rows, std::uint32_t seed) {
  if (nrows < 0 || ncols < 0 || short_max_nnz < 0 || long_nnz < 0 || heavy_rows < 0) {
    throw SparseError("skewed_csr: dimensions and row lengths must be nonnegative");
  }
  if (heavy_rows > nrows) {
    throw SparseError("skewed_csr: heavy_rows cannot exceed nrows");
  }
  const Index short_len = std::min(short_max_nnz, ncols);
  const Index long_len = std::min(long_nnz, ncols);
  const long long nnz64 =
      static_cast<long long>(heavy_rows) * static_cast<long long>(long_len) +
      static_cast<long long>(nrows - heavy_rows) * static_cast<long long>(short_len);
  if (nnz64 > static_cast<long long>(std::numeric_limits<Index>::max())) {
    throw SparseError("skewed_csr: requested nonzeros exceed 32-bit CSR capacity");
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> value_dist(-1.0, 1.0);
  std::vector<Index> candidates(static_cast<std::size_t>(std::max(ncols, Index(0))));
  for (Index j = 0; j < ncols; ++j) {
    candidates[static_cast<std::size_t>(j)] = j;
  }
  std::vector<Index> rows;
  std::vector<Index> cols;
  std::vector<T> values;
  for (Index i = 0; i < nrows; ++i) {
    const Index len = (ncols == 0) ? 0 : ((i < heavy_rows) ? long_len : short_len);
    std::shuffle(candidates.begin(), candidates.end(), rng);
    std::vector<Index> chosen(candidates.begin(), candidates.begin() + len);
    std::sort(chosen.begin(), chosen.end());
    for (Index col : chosen) {
      rows.push_back(i);
      cols.push_back(col);
      T value = static_cast<T>(value_dist(rng));
      if (value == T(0)) {
        value = T(0.25);
      }
      values.push_back(value);
    }
  }
  return csr_from_coo(nrows, ncols, rows, cols, values, true);
}

// Deterministic long-row matrix. Every row stores min(row_nnz, ncols) entries.
template <typename T>
CsrMatrix<T> long_row_csr(Index nrows, Index ncols, Index row_nnz, std::uint32_t seed) {
  if (nrows < 0 || ncols < 0 || row_nnz < 0) {
    throw SparseError("long_row_csr: dimensions and row_nnz must be nonnegative");
  }
  return skewed_csr<T>(nrows, ncols, row_nnz, row_nnz, nrows, seed);
}

template <typename T>
std::vector<T> deterministic_vector(Index n, std::uint32_t seed) {
  if (n < 0) {
    throw SparseError("deterministic_vector: n must be nonnegative");
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<T> x(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) {
    x[static_cast<std::size_t>(i)] = static_cast<T>(dist(rng));
  }
  return x;
}

}  // namespace sparse

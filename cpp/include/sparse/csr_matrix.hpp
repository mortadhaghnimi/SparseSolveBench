#pragma once

#include "sparse/exception.hpp"
#include "sparse/types.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sparse {

template <typename T>
class CsrMatrix {
  static_assert(is_supported_scalar_v<T>, "CsrMatrix supports float and double");

 public:
  CsrMatrix() : nrows_(0), ncols_(0), row_offsets_(1, 0) {}

  CsrMatrix(Index nrows, Index ncols, std::vector<Index> row_offsets,
            std::vector<Index> col_indices, std::vector<T> values)
      : nrows_(nrows),
        ncols_(ncols),
        row_offsets_(std::move(row_offsets)),
        col_indices_(std::move(col_indices)),
        values_(std::move(values)) {
    validate();
  }

  Index nrows() const { return nrows_; }
  Index ncols() const { return ncols_; }
  Index nnz() const { return static_cast<Index>(values_.size()); }

  const std::vector<Index>& row_offsets() const { return row_offsets_; }
  const std::vector<Index>& col_indices() const { return col_indices_; }
  const std::vector<T>& values() const { return values_; }

  std::vector<Index>& row_offsets() { return row_offsets_; }
  std::vector<Index>& col_indices() { return col_indices_; }
  std::vector<T>& values() { return values_; }

  Index row_length(Index row) const {
    if (row < 0 || row >= nrows_) {
      throw SparseError("row_length: row index out of range");
    }
    return row_offsets_[static_cast<std::size_t>(row) + 1] -
           row_offsets_[static_cast<std::size_t>(row)];
  }

  bool has_empty_rows() const {
    for (Index i = 0; i < nrows_; ++i) {
      if (row_length(i) == 0) {
        return true;
      }
    }
    return false;
  }

  void validate() const {
    if (nrows_ < 0 || ncols_ < 0) {
      throw SparseError("CSR dimensions must be nonnegative");
    }
    if (row_offsets_.size() != static_cast<std::size_t>(nrows_) + 1) {
      std::ostringstream msg;
      msg << "row_offsets size must be nrows+1 (" << (static_cast<long long>(nrows_) + 1)
          << "), got " << row_offsets_.size();
      throw SparseError(msg.str());
    }
    if (col_indices_.size() != values_.size()) {
      throw SparseError("col_indices and values must have the same length");
    }
    if (values_.size() > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
      throw SparseError("nnz exceeds 32-bit index range");
    }
    if (row_offsets_.front() != 0) {
      throw SparseError("row_offsets[0] must be 0");
    }
    for (Index i = 0; i < nrows_; ++i) {
      const Index start = row_offsets_[static_cast<std::size_t>(i)];
      const Index end = row_offsets_[static_cast<std::size_t>(i) + 1];
      if (start < 0 || end < 0) {
        throw SparseError("row_offsets must be nonnegative");
      }
      if (end < start) {
        std::ostringstream msg;
        msg << "row_offsets must be nondecreasing; row " << i << " has start " << start
            << " and end " << end;
        throw SparseError(msg.str());
      }
    }
    if (row_offsets_.back() != nnz()) {
      std::ostringstream msg;
      msg << "row_offsets[nrows] must equal nnz (" << nnz() << "), got "
          << row_offsets_.back();
      throw SparseError(msg.str());
    }
    for (Index k = 0; k < nnz(); ++k) {
      const Index col = col_indices_[static_cast<std::size_t>(k)];
      if (col < 0 || col >= ncols_) {
        std::ostringstream msg;
        msg << "column index out of range at nnz position " << k << ": " << col
            << " (ncols=" << ncols_ << ")";
        throw SparseError(msg.str());
      }
    }
  }

  bool columns_sorted() const {
    for (Index i = 0; i < nrows_; ++i) {
      const Index start = row_offsets_[static_cast<std::size_t>(i)];
      const Index end = row_offsets_[static_cast<std::size_t>(i) + 1];
      for (Index k = start + 1; k < end; ++k) {
        if (col_indices_[static_cast<std::size_t>(k)] <
            col_indices_[static_cast<std::size_t>(k) - 1]) {
          return false;
        }
      }
    }
    return true;
  }

  void sort_and_sum_duplicates() {
    std::vector<Index> new_offsets(static_cast<std::size_t>(nrows_) + 1, 0);
    std::vector<Index> new_cols;
    std::vector<T> new_vals;
    new_cols.reserve(values_.size());
    new_vals.reserve(values_.size());

    std::vector<std::pair<Index, T>> entries;
    for (Index i = 0; i < nrows_; ++i) {
      entries.clear();
      const Index start = row_offsets_[static_cast<std::size_t>(i)];
      const Index end = row_offsets_[static_cast<std::size_t>(i) + 1];
      for (Index k = start; k < end; ++k) {
        entries.emplace_back(col_indices_[static_cast<std::size_t>(k)],
                             values_[static_cast<std::size_t>(k)]);
      }
      std::sort(entries.begin(), entries.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      const Index row_begin = new_offsets[static_cast<std::size_t>(i)];
      for (const auto& entry : entries) {
        if (static_cast<Index>(new_cols.size()) > row_begin &&
            new_cols.back() == entry.first) {
          new_vals.back() += entry.second;
        } else {
          new_cols.push_back(entry.first);
          new_vals.push_back(entry.second);
        }
      }
      new_offsets[static_cast<std::size_t>(i) + 1] = static_cast<Index>(new_vals.size());
    }
    row_offsets_.swap(new_offsets);
    col_indices_.swap(new_cols);
    values_.swap(new_vals);
    validate();
  }

  template <typename U>
  CsrMatrix<U> cast() const {
    std::vector<U> converted(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) {
      converted[i] = static_cast<U>(values_[i]);
    }
    return CsrMatrix<U>(nrows_, ncols_, row_offsets_, col_indices_, std::move(converted));
  }

 private:
  Index nrows_ = 0;
  Index ncols_ = 0;
  std::vector<Index> row_offsets_;
  std::vector<Index> col_indices_;
  std::vector<T> values_;
};

template <typename T>
CsrMatrix<T> csr_from_coo(Index nrows, Index ncols, const std::vector<Index>& rows,
                          const std::vector<Index>& cols, const std::vector<T>& values,
                          bool sum_duplicates = true) {
  if (nrows < 0 || ncols < 0) {
    throw SparseError("COO dimensions must be nonnegative");
  }
  if (rows.size() != cols.size() || rows.size() != values.size()) {
    throw SparseError("COO rows, cols and values must have the same length");
  }
  if (rows.size() > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
    throw SparseError("COO nnz exceeds 32-bit index range");
  }

  std::vector<Index> row_offsets(static_cast<std::size_t>(nrows) + 1, 0);
  for (std::size_t k = 0; k < rows.size(); ++k) {
    if (rows[k] < 0 || rows[k] >= nrows) {
      throw SparseError("COO row index out of range");
    }
    if (cols[k] < 0 || cols[k] >= ncols) {
      throw SparseError("COO column index out of range");
    }
    row_offsets[static_cast<std::size_t>(rows[k]) + 1] += 1;
  }
  for (Index i = 0; i < nrows; ++i) {
    row_offsets[static_cast<std::size_t>(i) + 1] +=
        row_offsets[static_cast<std::size_t>(i)];
  }

  std::vector<Index> next = row_offsets;
  std::vector<Index> col_indices(rows.size(), 0);
  std::vector<T> csr_values(rows.size(), T(0));
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const Index dest = next[static_cast<std::size_t>(rows[k])]++;
    col_indices[static_cast<std::size_t>(dest)] = cols[k];
    csr_values[static_cast<std::size_t>(dest)] = values[k];
  }

  CsrMatrix<T> matrix(nrows, ncols, std::move(row_offsets), std::move(col_indices),
                      std::move(csr_values));
  if (sum_duplicates) {
    matrix.sort_and_sum_duplicates();
  }
  return matrix;
}

}  // namespace sparse

#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/types.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sparse {

struct MatrixStats {
  Index nrows = 0;
  Index ncols = 0;
  Index nnz = 0;
  double mean_nnz_per_row = 0.0;
  double median_nnz_per_row = 0.0;
  double p25_nnz_per_row = 0.0;
  double p75_nnz_per_row = 0.0;
  Index min_nnz_per_row = 0;
  Index max_nnz_per_row = 0;
  double stddev_nnz_per_row = 0.0;
  double empty_row_fraction = 0.0;
  Index rows_len_1_to_8 = 0;
  Index rows_len_9_to_32 = 0;
  Index rows_len_gt_32 = 0;
};

template <typename T>
MatrixStats characterize_csr(const CsrMatrix<T>& matrix) {
  MatrixStats stats;
  stats.nrows = matrix.nrows();
  stats.ncols = matrix.ncols();
  stats.nnz = matrix.nnz();
  if (stats.nrows <= 0) {
    return stats;
  }

  std::vector<Index> lengths(static_cast<std::size_t>(stats.nrows), 0);
  Index empty = 0;
  double sum = 0.0;
  for (Index i = 0; i < stats.nrows; ++i) {
    const Index len = matrix.row_length(i);
    lengths[static_cast<std::size_t>(i)] = len;
    stats.max_nnz_per_row = std::max(stats.max_nnz_per_row, len);
    if (i == 0 || len < stats.min_nnz_per_row) {
      stats.min_nnz_per_row = len;
    }
    if (len == 0) {
      ++empty;
    } else if (len <= 8) {
      ++stats.rows_len_1_to_8;
    } else if (len <= 32) {
      ++stats.rows_len_9_to_32;
    } else {
      ++stats.rows_len_gt_32;
    }
    sum += static_cast<double>(len);
  }
  stats.mean_nnz_per_row = sum / static_cast<double>(stats.nrows);
  stats.empty_row_fraction = static_cast<double>(empty) / static_cast<double>(stats.nrows);

  std::sort(lengths.begin(), lengths.end());
  const std::size_t n = lengths.size();
  auto percentile = [&](double p) {
    if (n == 1) {
      return static_cast<double>(lengths[0]);
    }
    const double idx = p * static_cast<double>(n - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, n - 1);
    const double frac = idx - static_cast<double>(lo);
    return static_cast<double>(lengths[lo]) * (1.0 - frac) +
           static_cast<double>(lengths[hi]) * frac;
  };
  stats.median_nnz_per_row = percentile(0.5);
  stats.p25_nnz_per_row = percentile(0.25);
  stats.p75_nnz_per_row = percentile(0.75);

  double sq = 0.0;
  for (Index len : lengths) {
    const double delta = static_cast<double>(len) - stats.mean_nnz_per_row;
    sq += delta * delta;
  }
  stats.stddev_nnz_per_row =
      (stats.nrows > 1) ? std::sqrt(sq / static_cast<double>(stats.nrows - 1)) : 0.0;
  return stats;
}

// Interpretable dispatch used by cuda_adaptive. Thresholds follow the thread
// mapping, not a tuning pass on the published evaluation matrices:
// - max row length <= 8: several short rows can share a warp
// - mean row length >= 32: a full warp can stay busy on one row
// - otherwise: one thread per row
inline Backend select_adaptive_backend(const MatrixStats& stats) {
  if (stats.max_nnz_per_row <= 8) {
    return Backend::CudaShortRows;
  }
  if (stats.mean_nnz_per_row >= 32.0) {
    return Backend::CudaWarpPerRow;
  }
  return Backend::CudaThreadPerRow;
}

}  // namespace sparse

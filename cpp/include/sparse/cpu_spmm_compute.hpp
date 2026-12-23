#pragma once

#include "sparse/cpu_compute.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/csr_matrix.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace sparse {

// Compute-only CSR SpMM in the working precision. Each nonzero is read once and
// updates a whole output row, so the inner loop is contiguous in B and C. The
// matrix must already be validated. Uses OpenMP when the build enables it.
// cpu_spmm() stays the correctness reference; use this path for CPU timings.
template <typename T>
void cpu_spmm_compute(const CsrMatrix<T>& matrix, const std::vector<T>& dense_b, Index width,
                      std::vector<T>& dense_c) {
  validate_spmm_layout(matrix.ncols(), matrix.nrows(), width, width, width);
  const std::size_t w = static_cast<std::size_t>(width);
  if (dense_b.size() != static_cast<std::size_t>(matrix.ncols()) * w) {
    throw SparseError("cpu_spmm_compute: B size must equal ncols * width");
  }
  if (!dense_b.empty() && !dense_c.empty() && dense_b.data() == dense_c.data()) {
    throw SparseError("cpu_spmm_compute: aliased B and C buffers are unsupported");
  }
  dense_c.resize(static_cast<std::size_t>(matrix.nrows()) * w);
  const Index* row_offsets = matrix.row_offsets().data();
  const Index* col_indices = matrix.col_indices().data();
  const T* values = matrix.values().data();
  const T* b = dense_b.data();
  T* c = dense_c.data();

  const auto compute_row = [=](Index i) {
    T* out = c + static_cast<std::size_t>(i) * w;
    std::fill(out, out + w, T(0));
    for (Index k = row_offsets[i]; k < row_offsets[i + 1]; ++k) {
      const T value = values[k];
      const T* in = b + static_cast<std::size_t>(col_indices[k]) * w;
      for (std::size_t f = 0; f < w; ++f) {
        out[f] += value * in[f];
      }
    }
  };

  const Index nrows = matrix.nrows();
#ifdef SPARSE_HAS_OPENMP
  Index max_row = 0;
  for (Index i = 0; i < nrows; ++i) {
    max_row = std::max(max_row, matrix.row_length(i));
  }
  const double mean =
      nrows > 0 ? static_cast<double>(matrix.nnz()) / static_cast<double>(nrows) : 0.0;
  if (std::string(openmp_schedule_name(max_row, mean)) == "dynamic") {
#pragma omp parallel for schedule(dynamic, 32)
    for (Index i = 0; i < nrows; ++i) {
      compute_row(i);
    }
    return;
  }
#pragma omp parallel for schedule(static)
#endif
  for (Index i = 0; i < nrows; ++i) {
    compute_row(i);
  }
}

}  // namespace sparse

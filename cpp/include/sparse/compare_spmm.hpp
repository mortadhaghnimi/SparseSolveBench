#pragma once

#include "sparse/compare.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/csr_matrix.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace sparse {

// |C_if - ref_if| <= atol + rtol * sum_k |A_ik * B_kf|
template <typename T>
ErrorReport<T> compare_spmm(const CsrMatrix<T>& matrix, const std::vector<T>& dense_b,
                           Index width, const std::vector<T>& reference,
                           const std::vector<T>& candidate, T atol, T rtol) {
  const std::size_t expected =
      static_cast<std::size_t>(matrix.nrows()) * static_cast<std::size_t>(width);
  if (reference.size() != expected || candidate.size() != expected) {
    throw SparseError("compare_spmm: output size must equal nrows * width");
  }
  ErrorReport<T> report;
  for (Index i = 0; i < matrix.nrows(); ++i) {
    const Index start = matrix.row_offsets()[static_cast<std::size_t>(i)];
    const Index end = matrix.row_offsets()[static_cast<std::size_t>(i) + 1];
    for (Index f = 0; f < width; ++f) {
      const std::size_t idx =
          static_cast<std::size_t>(i) * static_cast<std::size_t>(width) +
          static_cast<std::size_t>(f);
      const T ref = reference[idx];
      const T got = candidate[idx];
      if (!std::isfinite(static_cast<double>(ref)) ||
          !std::isfinite(static_cast<double>(got))) {
        report.passed = false;
        report.max_abs_index = idx;
        report.max_rel_index = idx;
        report.max_abs = std::numeric_limits<T>::infinity();
        report.max_rel = std::numeric_limits<T>::infinity();
        return report;
      }
      double magnitude = 0.0;
      for (Index k = start; k < end; ++k) {
        const Index col = matrix.col_indices()[static_cast<std::size_t>(k)];
        magnitude += std::abs(
            static_cast<double>(matrix.values()[static_cast<std::size_t>(k)]) *
            static_cast<double>(
                dense_b[static_cast<std::size_t>(col) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(f)]));
      }
      const T abs_err = std::abs(got - ref);
      const T scale = static_cast<T>(magnitude);
      const T rel_err = (scale > T(0)) ? (abs_err / scale) : abs_err;
      if (abs_err > report.max_abs) {
        report.max_abs = abs_err;
        report.max_abs_index = idx;
      }
      if (rel_err > report.max_rel) {
        report.max_rel = rel_err;
        report.max_rel_index = idx;
      }
      if (abs_err > atol + rtol * scale) {
        report.passed = false;
      }
    }
  }
  return report;
}

}  // namespace sparse

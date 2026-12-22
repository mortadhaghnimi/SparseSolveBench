#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/types.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace sparse {

template <typename T>
struct ErrorReport {
  T max_abs = T(0);
  T max_rel = T(0);
  std::size_t max_abs_index = 0;
  std::size_t max_rel_index = 0;
  bool passed = true;
};

template <typename T>
ErrorReport<T> compare_vectors(const std::vector<T>& reference,
                               const std::vector<T>& candidate, T atol, T rtol) {
  if (reference.size() != candidate.size()) {
    throw SparseError("compare_vectors: size mismatch (" +
                      std::to_string(reference.size()) + " vs " +
                      std::to_string(candidate.size()) + ")");
  }
  if (atol < T(0) || rtol < T(0)) {
    throw SparseError("compare_vectors: tolerances must be nonnegative");
  }

  ErrorReport<T> report;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const T ref = reference[i];
    const T got = candidate[i];
    if (!std::isfinite(static_cast<double>(ref)) ||
        !std::isfinite(static_cast<double>(got))) {
      report.passed = false;
      report.max_abs_index = i;
      report.max_rel_index = i;
      report.max_abs = std::numeric_limits<T>::infinity();
      report.max_rel = std::numeric_limits<T>::infinity();
      return report;
    }
    const T abs_err = std::abs(got - ref);
    const T scale = std::abs(ref);
    const T rel_err = (scale > T(0)) ? (abs_err / scale) : abs_err;
    if (abs_err > report.max_abs) {
      report.max_abs = abs_err;
      report.max_abs_index = i;
    }
    if (rel_err > report.max_rel) {
      report.max_rel = rel_err;
      report.max_rel_index = i;
    }
    if (abs_err > atol + rtol * scale) {
      report.passed = false;
    }
  }
  return report;
}

template <typename T>
std::string format_error_report(const ErrorReport<T>& report) {
  std::ostringstream out;
  out << "max_abs=" << report.max_abs << " at i=" << report.max_abs_index
      << ", max_rel=" << report.max_rel << " at i=" << report.max_rel_index
      << ", passed=" << (report.passed ? "true" : "false");
  return out.str();
}

template <typename T>
void require_close(const std::vector<T>& reference, const std::vector<T>& candidate,
                   T atol, T rtol, const std::string& label) {
  const ErrorReport<T> report = compare_vectors(reference, candidate, atol, rtol);
  if (!report.passed) {
    throw SparseError(label + " failed: " + format_error_report(report));
  }
}

template <typename T>
void default_spmv_tolerances(T* atol, T* rtol) {
  if constexpr (std::is_same_v<T, float>) {
    *atol = T(1e-4);
    *rtol = T(5e-4);
  } else {
    *atol = T(1e-12);
    *rtol = T(1e-10);
  }
}

// Compare SpMV outputs using a row-magnitude scale:
// |candidate_i - reference_i| <= atol + rtol * sum_k |A_ik * x_k|.
// max_rel is max_i |candidate_i - reference_i| / sum_k |A_ik * x_k|
// when the row magnitude is positive. This remains meaningful when
// cancellation makes |reference_i| small.
template <typename T>
ErrorReport<T> compare_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                           const std::vector<T>& reference, const std::vector<T>& candidate,
                           T atol, T rtol) {
  if (reference.size() != static_cast<std::size_t>(matrix.nrows()) ||
      candidate.size() != reference.size()) {
    throw SparseError("compare_spmv: output size must equal nrows");
  }
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("compare_spmv: x length must equal ncols");
  }

  ErrorReport<T> report;
  for (Index i = 0; i < matrix.nrows(); ++i) {
    const std::size_t row = static_cast<std::size_t>(i);
    const T ref = reference[row];
    const T got = candidate[row];
    if (!std::isfinite(static_cast<double>(ref)) ||
        !std::isfinite(static_cast<double>(got))) {
      report.passed = false;
      report.max_abs_index = row;
      report.max_rel_index = row;
      report.max_abs = std::numeric_limits<T>::infinity();
      report.max_rel = std::numeric_limits<T>::infinity();
      return report;
    }

    double magnitude = 0.0;
    const Index start = matrix.row_offsets()[row];
    const Index end = matrix.row_offsets()[row + 1];
    for (Index k = start; k < end; ++k) {
      const std::size_t kk = static_cast<std::size_t>(k);
      magnitude += std::abs(static_cast<double>(matrix.values()[kk]) *
                            static_cast<double>(x[static_cast<std::size_t>(matrix.col_indices()[kk])]));
    }

    const T abs_err = std::abs(got - ref);
    const T scale = static_cast<T>(magnitude);
    const T rel_err = (scale > T(0)) ? (abs_err / scale) : abs_err;
    if (abs_err > report.max_abs) {
      report.max_abs = abs_err;
      report.max_abs_index = row;
    }
    if (rel_err > report.max_rel) {
      report.max_rel = rel_err;
      report.max_rel_index = row;
    }
    if (abs_err > atol + rtol * scale) {
      report.passed = false;
    }
  }
  return report;
}

template <typename T>
void require_spmv_close(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                        const std::vector<T>& reference, const std::vector<T>& candidate,
                        const std::string& label) {
  T atol = T(0);
  T rtol = T(0);
  default_spmv_tolerances(&atol, &rtol);
  const ErrorReport<T> report = compare_spmv(matrix, x, reference, candidate, atol, rtol);
  if (!report.passed) {
    throw SparseError(label + " failed: " + format_error_report(report));
  }
}

}  // namespace sparse

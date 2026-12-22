#pragma once

#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/types.hpp"

#include <algorithm>
#include <string>
#include <vector>

#ifdef SPARSE_HAS_OPENMP
#include <omp.h>
#endif

namespace sparse {

inline bool openmp_compiled() {
#ifdef SPARSE_HAS_OPENMP
  return true;
#else
  return false;
#endif
}

inline int openmp_max_threads() {
#ifdef SPARSE_HAS_OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline void set_cpu_thread_count(int threads) {
  if (threads < 1) {
    throw SparseError("CPU thread count must be >= 1");
  }
#ifdef SPARSE_HAS_OPENMP
  omp_set_num_threads(threads);
#else
  if (threads != 1) {
    throw SparseError("OpenMP is not available in this build; thread count must be 1");
  }
#endif
}

inline void require_no_alias(const std::vector<float>& x, const std::vector<float>& y) {
  if (!x.empty() && !y.empty() && x.data() == y.data()) {
    throw SparseError("SpMV does not support aliased x and y buffers");
  }
}

inline void require_no_alias(const std::vector<double>& x, const std::vector<double>& y) {
  if (!x.empty() && !y.empty() && x.data() == y.data()) {
    throw SparseError("SpMV does not support aliased x and y buffers");
  }
}

// Validate once before a timed compute-only loop. Aliasing of x and y is unsupported.
template <typename T>
void prepare_cpu_compute(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                         std::vector<T>& y) {
  matrix.validate();
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("cpu compute SpMV: x length must equal ncols");
  }
  require_no_alias(x, y);
  y.resize(static_cast<std::size_t>(matrix.nrows()));
}

inline const char* openmp_schedule_name(Index max_row_nnz, double mean_row_nnz) {
  if (mean_row_nnz > 0.0 && static_cast<double>(max_row_nnz) > 8.0 * mean_row_nnz) {
    return "dynamic";
  }
  return "static";
}

// Compute-only CSR SpMV. CSR and vector sizes must already be validated.
// Accumulation uses the working precision T. Output storage is reused.
template <typename T>
void cpu_spmv_serial_compute(const CsrMatrix<T>& matrix, const T* x, T* y) {
  const auto& row_offsets = matrix.row_offsets();
  const auto& col_indices = matrix.col_indices();
  const auto& values = matrix.values();
  for (Index i = 0; i < matrix.nrows(); ++i) {
    T sum = T(0);
    const Index start = row_offsets[static_cast<std::size_t>(i)];
    const Index end = row_offsets[static_cast<std::size_t>(i) + 1];
    for (Index k = start; k < end; ++k) {
      sum += values[static_cast<std::size_t>(k)] *
             x[static_cast<std::size_t>(col_indices[static_cast<std::size_t>(k)])];
    }
    y[static_cast<std::size_t>(i)] = sum;
  }
}

template <typename T>
void cpu_spmv_openmp_compute(const CsrMatrix<T>& matrix, const T* x, T* y) {
#ifndef SPARSE_HAS_OPENMP
  cpu_spmv_serial_compute(matrix, x, y);
#else
  const auto& row_offsets = matrix.row_offsets();
  const auto& col_indices = matrix.col_indices();
  const auto& values = matrix.values();
  Index max_row = 0;
  for (Index i = 0; i < matrix.nrows(); ++i) {
    max_row = std::max(max_row, matrix.row_length(i));
  }
  const double mean =
      matrix.nrows() > 0 ? static_cast<double>(matrix.nnz()) / static_cast<double>(matrix.nrows())
                         : 0.0;
  const bool use_dynamic = std::string(openmp_schedule_name(max_row, mean)) == "dynamic";

  if (use_dynamic) {
#pragma omp parallel for schedule(dynamic, 32)
    for (Index i = 0; i < matrix.nrows(); ++i) {
      T sum = T(0);
      const Index start = row_offsets[static_cast<std::size_t>(i)];
      const Index end = row_offsets[static_cast<std::size_t>(i) + 1];
      for (Index k = start; k < end; ++k) {
        sum += values[static_cast<std::size_t>(k)] *
               x[static_cast<std::size_t>(col_indices[static_cast<std::size_t>(k)])];
      }
      y[static_cast<std::size_t>(i)] = sum;
    }
  } else {
#pragma omp parallel for schedule(static)
    for (Index i = 0; i < matrix.nrows(); ++i) {
      T sum = T(0);
      const Index start = row_offsets[static_cast<std::size_t>(i)];
      const Index end = row_offsets[static_cast<std::size_t>(i) + 1];
      for (Index k = start; k < end; ++k) {
        sum += values[static_cast<std::size_t>(k)] *
               x[static_cast<std::size_t>(col_indices[static_cast<std::size_t>(k)])];
      }
      y[static_cast<std::size_t>(i)] = sum;
    }
  }
#endif
}

template <typename T>
void cpu_spmv_compute(CpuComputeKind kind, const CsrMatrix<T>& matrix, const std::vector<T>& x,
                      std::vector<T>& y) {
  prepare_cpu_compute(matrix, x, y);
  if (kind == CpuComputeKind::Reference) {
    cpu_spmv(matrix, x, y);
    return;
  }
  if (kind == CpuComputeKind::OpenMP) {
    if (!openmp_compiled()) {
      throw SparseError("cpu_openmp_compute requires an OpenMP-enabled build");
    }
    cpu_spmv_openmp_compute(matrix, x.data(), y.data());
    return;
  }
  cpu_spmv_serial_compute(matrix, x.data(), y.data());
}

}  // namespace sparse

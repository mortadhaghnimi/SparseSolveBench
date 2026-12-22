#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/matrix_stats.hpp"
#include "sparse/types.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>

#include <cstddef>
#include <vector>

namespace sparse {

template <typename T>
void launch_spmv_thread_per_row(Index nrows, const Index* row_offsets,
                                const Index* col_indices, const T* values, const T* x,
                                T* y, cudaStream_t stream = nullptr);

template <typename T>
void launch_spmv_warp_per_row(Index nrows, const Index* row_offsets,
                              const Index* col_indices, const T* values, const T* x, T* y,
                              cudaStream_t stream = nullptr);

template <typename T>
void launch_spmv_short_rows(Index nrows, const Index* row_offsets,
                            const Index* col_indices, const T* values, const T* x, T* y,
                            cudaStream_t stream = nullptr);

template <typename T>
void launch_spmv_generated(Backend backend, Index nrows, const Index* row_offsets,
                           const Index* col_indices, const T* values, const T* x, T* y,
                           cudaStream_t stream = nullptr);

Backend resolve_cuda_backend(Backend backend, const MatrixStats& stats);

template <typename T>
void cuda_spmv_host(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
                    std::vector<T>& y, cudaStream_t stream = nullptr);

class CusparseHandle {
 public:
  CusparseHandle();
  CusparseHandle(const CusparseHandle&) = delete;
  CusparseHandle& operator=(const CusparseHandle&) = delete;
  ~CusparseHandle();
  cusparseHandle_t get() const { return handle_; }

 private:
  cusparseHandle_t handle_ = nullptr;
};

template <typename T>
class CusparseCsrSpmv {
 public:
  CusparseCsrSpmv(CusparseHandle& handle, Index nrows, Index ncols, Index nnz,
                  const Index* row_offsets, const Index* col_indices, const T* values);
  CusparseCsrSpmv(const CusparseCsrSpmv&) = delete;
  CusparseCsrSpmv& operator=(const CusparseCsrSpmv&) = delete;
  ~CusparseCsrSpmv();

  void prepare(const T* x, T* y, cudaStream_t stream = nullptr);
  void multiply_prepared(cudaStream_t stream = nullptr);
  void multiply(const T* x, T* y, cudaStream_t stream = nullptr);

 private:
  void ensure_vectors(const T* x, T* y);
  void ensure_workspace();

  CusparseHandle* handle_ = nullptr;
  cusparseSpMatDescr_t mat_ = nullptr;
  cusparseDnVecDescr_t vec_x_ = nullptr;
  cusparseDnVecDescr_t vec_y_ = nullptr;
  void* workspace_ = nullptr;
  std::size_t workspace_bytes_ = 0;
  bool workspace_queried_ = false;
  Index nrows_ = 0;
  Index ncols_ = 0;
};

}  // namespace sparse

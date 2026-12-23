#include "sparse/cpu_spmm.hpp"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmm.hpp"
#include "sparse/exception.hpp"

#include <type_traits>

namespace sparse {
namespace {

template <typename T>
cudaDataType_t cuda_data_type() {
  if constexpr (std::is_same_v<T, float>) {
    return CUDA_R_32F;
  } else {
    return CUDA_R_64F;
  }
}

}  // namespace

template <typename T>
CusparseCsrSpmm<T>::CusparseCsrSpmm(CusparseHandle& handle, Index nrows, Index ncols,
                                   Index nnz, Index width, const Index* row_offsets,
                                   const Index* col_indices, const T* values)
    : handle_(&handle), nrows_(nrows), ncols_(ncols), width_(width) {
  SPARSE_CUSPARSE_CHECK(cusparseCreateCsr(
      &mat_, nrows, ncols, nnz, const_cast<Index*>(row_offsets),
      const_cast<Index*>(col_indices), const_cast<T*>(values), CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_data_type<T>()));
}

template <typename T>
CusparseCsrSpmm<T>::~CusparseCsrSpmm() {
  if (mat_b_ != nullptr) {
    cusparseDestroyDnMat(mat_b_);
  }
  if (mat_c_ != nullptr) {
    cusparseDestroyDnMat(mat_c_);
  }
  if (mat_ != nullptr) {
    cusparseDestroySpMat(mat_);
  }
  if (workspace_ != nullptr) {
    cudaFree(workspace_);
  }
}

template <typename T>
void CusparseCsrSpmm<T>::ensure_matrices(const T* dense_b, T* dense_c) {
  if (mat_b_ == nullptr) {
    SPARSE_CUSPARSE_CHECK(cusparseCreateDnMat(&mat_b_, ncols_, width_, width_,
                                              const_cast<T*>(dense_b), cuda_data_type<T>(),
                                              CUSPARSE_ORDER_ROW));
  } else {
    SPARSE_CUSPARSE_CHECK(cusparseDnMatSetValues(mat_b_, const_cast<T*>(dense_b)));
  }
  if (mat_c_ == nullptr) {
    SPARSE_CUSPARSE_CHECK(cusparseCreateDnMat(&mat_c_, nrows_, width_, width_, dense_c,
                                              cuda_data_type<T>(), CUSPARSE_ORDER_ROW));
  } else {
    SPARSE_CUSPARSE_CHECK(cusparseDnMatSetValues(mat_c_, dense_c));
  }
}

template <typename T>
void CusparseCsrSpmm<T>::ensure_workspace() {
  if (workspace_queried_) {
    return;
  }
  const T alpha = T(1);
  const T beta = T(0);
  SPARSE_CUSPARSE_CHECK(cusparseSpMM_bufferSize(
      handle_->get(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha, mat_, mat_b_, &beta, mat_c_, cuda_data_type<T>(), CUSPARSE_SPMM_ALG_DEFAULT,
      &workspace_bytes_));
  if (workspace_bytes_ > 0) {
    SPARSE_CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_));
  }
  workspace_queried_ = true;
}

template <typename T>
void CusparseCsrSpmm<T>::multiply(const T* dense_b, T* dense_c, cudaStream_t stream) {
  if (dense_b != nullptr && dense_c != nullptr && dense_b == dense_c) {
    throw SparseError("CusparseCsrSpmm: aliased B and C buffers are unsupported");
  }
  SPARSE_CUSPARSE_CHECK(cusparseSetStream(handle_->get(), stream));
  ensure_matrices(dense_b, dense_c);
  ensure_workspace();
  const T alpha = T(1);
  const T beta = T(0);
  SPARSE_CUSPARSE_CHECK(cusparseSpMM(
      handle_->get(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha, mat_, mat_b_, &beta, mat_c_, cuda_data_type<T>(), CUSPARSE_SPMM_ALG_DEFAULT,
      workspace_));
}

template <typename T>
void cusparse_spmm_host(const CsrMatrix<T>& matrix, const std::vector<T>& dense_b,
                        Index width, std::vector<T>& dense_c, cudaStream_t stream) {
  matrix.validate();
  validate_spmm_layout(matrix.ncols(), matrix.nrows(), width, width, width);
  if (dense_b.size() != static_cast<std::size_t>(matrix.ncols()) *
                            static_cast<std::size_t>(width)) {
    throw SparseError("cusparse_spmm_host: B size must equal ncols * width");
  }
  if (!dense_b.empty() && !dense_c.empty() && dense_b.data() == dense_c.data()) {
    throw SparseError("cusparse_spmm_host: aliased B and C buffers are unsupported");
  }
  dense_c.assign(static_cast<std::size_t>(matrix.nrows()) * static_cast<std::size_t>(width),
                 T(0));
  if (matrix.nrows() == 0 || matrix.nnz() == 0) {
    return;
  }

  DeviceBuffer<Index> d_rows(matrix.row_offsets().size());
  DeviceBuffer<Index> d_cols(matrix.col_indices().size());
  DeviceBuffer<T> d_vals(matrix.values().size());
  DeviceBuffer<T> d_b(dense_b.size());
  DeviceBuffer<T> d_c(dense_c.size());
  d_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
  d_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
  d_vals.copy_from_host(matrix.values().data(), matrix.values().size());
  if (!dense_b.empty()) {
    d_b.copy_from_host(dense_b.data(), dense_b.size());
  }
  SPARSE_CUDA_CHECK(cudaMemsetAsync(d_c.get(), 0, dense_c.size() * sizeof(T), stream));
  CusparseHandle handle;
  CusparseCsrSpmm<T> plan(handle, matrix.nrows(), matrix.ncols(), matrix.nnz(), width,
                          d_rows.get(), d_cols.get(), d_vals.get());
  plan.multiply(d_b.get(), d_c.get(), stream);
  SPARSE_CUDA_CHECK(cudaStreamSynchronize(stream));
  d_c.copy_to_host(dense_c.data(), dense_c.size());
}

template class CusparseCsrSpmm<float>;
template class CusparseCsrSpmm<double>;
template void cusparse_spmm_host<float>(const CsrMatrix<float>&, const std::vector<float>&,
                                        Index, std::vector<float>&, cudaStream_t);
template void cusparse_spmm_host<double>(const CsrMatrix<double>&, const std::vector<double>&,
                                         Index, std::vector<double>&, cudaStream_t);

}  // namespace sparse

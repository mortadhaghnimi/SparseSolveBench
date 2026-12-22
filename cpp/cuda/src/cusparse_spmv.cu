#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmv.hpp"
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

CusparseHandle::CusparseHandle() { SPARSE_CUSPARSE_CHECK(cusparseCreate(&handle_)); }

CusparseHandle::~CusparseHandle() {
  if (handle_ != nullptr) {
    cusparseDestroy(handle_);
  }
}

template <typename T>
CusparseCsrSpmv<T>::CusparseCsrSpmv(CusparseHandle& handle, Index nrows, Index ncols,
                                   Index nnz, const Index* row_offsets,
                                   const Index* col_indices, const T* values)
    : handle_(&handle), nrows_(nrows), ncols_(ncols) {
  SPARSE_CUSPARSE_CHECK(cusparseCreateCsr(
      &mat_, nrows, ncols, nnz, const_cast<Index*>(row_offsets),
      const_cast<Index*>(col_indices), const_cast<T*>(values), CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_data_type<T>()));
}

template <typename T>
CusparseCsrSpmv<T>::~CusparseCsrSpmv() {
  if (vec_x_ != nullptr) {
    cusparseDestroyDnVec(vec_x_);
  }
  if (vec_y_ != nullptr) {
    cusparseDestroyDnVec(vec_y_);
  }
  if (mat_ != nullptr) {
    cusparseDestroySpMat(mat_);
  }
  if (workspace_ != nullptr) {
    cudaFree(workspace_);
  }
}

template <typename T>
void CusparseCsrSpmv<T>::ensure_vectors(const T* x, T* y) {
  if (vec_x_ == nullptr) {
    SPARSE_CUSPARSE_CHECK(
        cusparseCreateDnVec(&vec_x_, ncols_, const_cast<T*>(x), cuda_data_type<T>()));
  } else {
    SPARSE_CUSPARSE_CHECK(cusparseDnVecSetValues(vec_x_, const_cast<T*>(x)));
  }
  if (vec_y_ == nullptr) {
    SPARSE_CUSPARSE_CHECK(cusparseCreateDnVec(&vec_y_, nrows_, y, cuda_data_type<T>()));
  } else {
    SPARSE_CUSPARSE_CHECK(cusparseDnVecSetValues(vec_y_, y));
  }
}

template <typename T>
void CusparseCsrSpmv<T>::ensure_workspace() {
  if (workspace_queried_) {
    return;
  }
  const T alpha = T(1);
  const T beta = T(0);
  std::size_t needed = 0;
  SPARSE_CUSPARSE_CHECK(cusparseSpMV_bufferSize(
      handle_->get(), CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_, vec_x_, &beta, vec_y_,
      cuda_data_type<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &needed));
  workspace_bytes_ = needed;
  if (needed > 0) {
    SPARSE_CUDA_CHECK(cudaMalloc(&workspace_, needed));
  }
  workspace_queried_ = true;
}

template <typename T>
void CusparseCsrSpmv<T>::prepare(const T* x, T* y, cudaStream_t stream) {
  SPARSE_CUSPARSE_CHECK(cusparseSetStream(handle_->get(), stream));
  ensure_vectors(x, y);
  ensure_workspace();
}

template <typename T>
void CusparseCsrSpmv<T>::multiply_prepared(cudaStream_t stream) {
  if (vec_x_ == nullptr || vec_y_ == nullptr || !workspace_queried_) {
    throw SparseError("cuSPARSE multiply_prepared requires prepare()");
  }
  SPARSE_CUSPARSE_CHECK(cusparseSetStream(handle_->get(), stream));
  const T alpha = T(1);
  const T beta = T(0);
  SPARSE_CUSPARSE_CHECK(cusparseSpMV(handle_->get(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                                     &alpha, mat_, vec_x_, &beta, vec_y_, cuda_data_type<T>(),
                                     CUSPARSE_SPMV_ALG_DEFAULT, workspace_));
}

template <typename T>
void CusparseCsrSpmv<T>::multiply(const T* x, T* y, cudaStream_t stream) {
  prepare(x, y, stream);
  multiply_prepared(stream);
}

template class CusparseCsrSpmv<float>;
template class CusparseCsrSpmv<double>;

}  // namespace sparse

#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/cuda_spmv.hpp"
#include "sparse/types.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>
#include <vector>

namespace sparse {

enum class SpmmSchedule {
  ThreadPerRow,
  WarpPerRow,
  // One lane per (row, tile of 1, 4 or 8 output columns).
  TiledColumns1,
  TiledColumns4,
  TiledColumns8,
};

// Output columns per lane, or 0 for the schedules that are not tiled.
inline Index spmm_tile_columns(SpmmSchedule schedule) {
  switch (schedule) {
    case SpmmSchedule::TiledColumns1:
      return 1;
    case SpmmSchedule::TiledColumns4:
      return 4;
    case SpmmSchedule::TiledColumns8:
      return 8;
    default:
      return 0;
  }
}

inline const char* spmm_schedule_name(SpmmSchedule schedule) {
  switch (schedule) {
    case SpmmSchedule::ThreadPerRow:
      return "cuda_spmm_thread_per_row";
    case SpmmSchedule::WarpPerRow:
      return "cuda_spmm_warp_per_row";
    case SpmmSchedule::TiledColumns1:
      return "cuda_spmm_tiled_columns_1";
    case SpmmSchedule::TiledColumns4:
      return "cuda_spmm_tiled_columns_4";
    case SpmmSchedule::TiledColumns8:
      return "cuda_spmm_tiled_columns_8";
  }
  return "unknown";
}

template <typename T>
void launch_spmm_thread_per_row(Index nrows, Index width, Index ldb, Index ldc,
                                const Index* row_offsets, const Index* col_indices,
                                const T* values, const T* dense_b, T* dense_c,
                                cudaStream_t stream = nullptr);

template <typename T>
void launch_spmm_warp_per_row(Index nrows, Index width, Index ldb, Index ldc,
                              const Index* row_offsets, const Index* col_indices,
                              const T* values, const T* dense_b, T* dense_c,
                              cudaStream_t stream = nullptr);

// tile must be 1, 4 or 8. width does not have to be a multiple of tile.
template <typename T>
void launch_spmm_tiled_columns(Index nrows, Index width, Index ldb, Index ldc, Index tile,
                               const Index* row_offsets, const Index* col_indices,
                               const T* values, const T* dense_b, T* dense_c,
                               cudaStream_t stream = nullptr);

template <typename T>
void launch_spmm(SpmmSchedule schedule, Index nrows, Index width, Index ldb, Index ldc,
                 const Index* row_offsets, const Index* col_indices, const T* values,
                 const T* dense_b, T* dense_c, cudaStream_t stream = nullptr);

template <typename T>
void cuda_spmm_host(SpmmSchedule schedule, const CsrMatrix<T>& matrix,
                    const std::vector<T>& dense_b, Index width, std::vector<T>& dense_c,
                    cudaStream_t stream = nullptr);

template <typename T>
class CusparseCsrSpmm {
 public:
  CusparseCsrSpmm(CusparseHandle& handle, Index nrows, Index ncols, Index nnz, Index width,
                  const Index* row_offsets, const Index* col_indices, const T* values);
  CusparseCsrSpmm(const CusparseCsrSpmm&) = delete;
  CusparseCsrSpmm& operator=(const CusparseCsrSpmm&) = delete;
  ~CusparseCsrSpmm();

  void multiply(const T* dense_b, T* dense_c, cudaStream_t stream = nullptr);

 private:
  void ensure_matrices(const T* dense_b, T* dense_c);
  void ensure_workspace();

  CusparseHandle* handle_ = nullptr;
  cusparseSpMatDescr_t mat_ = nullptr;
  cusparseDnMatDescr_t mat_b_ = nullptr;
  cusparseDnMatDescr_t mat_c_ = nullptr;
  void* workspace_ = nullptr;
  std::size_t workspace_bytes_ = 0;
  bool workspace_queried_ = false;
  Index nrows_ = 0;
  Index ncols_ = 0;
  Index width_ = 0;
};

template <typename T>
void cusparse_spmm_host(const CsrMatrix<T>& matrix, const std::vector<T>& dense_b,
                        Index width, std::vector<T>& dense_c,
                        cudaStream_t stream = nullptr);

}  // namespace sparse

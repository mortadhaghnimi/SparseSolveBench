#include "dsl_generated_spmv.cuh"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_dsl_spmv.hpp"
#include "sparse/exception.hpp"

#include <limits>

namespace sparse {
namespace {

int grid_size(long long items, int block) {
  if (items <= 0) {
    return 0;
  }
  const long long blocks =
      (items + static_cast<long long>(block) - 1) / static_cast<long long>(block);
  if (blocks > static_cast<long long>(std::numeric_limits<int>::max())) {
    throw SparseError("CUDA grid dimension exceeds the 32-bit launch range");
  }
  return static_cast<int>(blocks);
}

}  // namespace

template <typename T>
void launch_dsl_spmv(DslSpmvSchedule schedule, Index nrows, const Index* row_offsets,
                     const Index* col_indices, const T* values, const T* x, T* y,
                     cudaStream_t stream) {
  if (nrows == 0) {
    return;
  }
  if (schedule == DslSpmvSchedule::Thread) {
    const int blocks = grid_size(nrows, dsl::k_dsl_spmv_thread_block);
    dsl::dsl_spmv_thread<T><<<blocks, dsl::k_dsl_spmv_thread_block, 0, stream>>>(
        nrows, row_offsets, col_indices, values, x, y);
  } else if (schedule == DslSpmvSchedule::Lpr8) {
    const long long threads =
        static_cast<long long>(nrows) * dsl::k_dsl_spmv_lpr8_lanes;
    const int blocks = grid_size(threads, dsl::k_dsl_spmv_lpr8_block);
    dsl::dsl_spmv_lpr8<T><<<blocks, dsl::k_dsl_spmv_lpr8_block, 0, stream>>>(
        nrows, row_offsets, col_indices, values, x, y);
  } else if (schedule == DslSpmvSchedule::Lpr16) {
    const long long threads =
        static_cast<long long>(nrows) * dsl::k_dsl_spmv_lpr16_lanes;
    const int blocks = grid_size(threads, dsl::k_dsl_spmv_lpr16_block);
    dsl::dsl_spmv_lpr16<T><<<blocks, dsl::k_dsl_spmv_lpr16_block, 0, stream>>>(
        nrows, row_offsets, col_indices, values, x, y);
  } else if (schedule == DslSpmvSchedule::Warp) {
    const long long threads =
        static_cast<long long>(nrows) * dsl::k_dsl_spmv_warp_lanes;
    const int blocks = grid_size(threads, dsl::k_dsl_spmv_warp_block);
    dsl::dsl_spmv_warp<T><<<blocks, dsl::k_dsl_spmv_warp_block, 0, stream>>>(
        nrows, row_offsets, col_indices, values, x, y);
  } else {
    throw SparseError("unsupported DSL SpMV schedule");
  }
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void cuda_dsl_spmv_host(DslSpmvSchedule schedule, const CsrMatrix<T>& matrix,
                       const std::vector<T>& x, std::vector<T>& y, cudaStream_t stream) {
  matrix.validate();
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("cuda_dsl_spmv_host: x length must equal ncols");
  }
  if (!x.empty() && !y.empty() && x.data() == y.data()) {
    throw SparseError("cuda_dsl_spmv_host: aliased x and y buffers are unsupported");
  }
  y.assign(static_cast<std::size_t>(matrix.nrows()), T(0));
  if (matrix.nrows() == 0) {
    return;
  }

  DeviceBuffer<Index> d_rows(matrix.row_offsets().size());
  DeviceBuffer<Index> d_cols(matrix.col_indices().size());
  DeviceBuffer<T> d_vals(matrix.values().size());
  DeviceBuffer<T> d_x(x.size());
  DeviceBuffer<T> d_y(y.size());
  d_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
  if (!matrix.col_indices().empty()) {
    d_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
    d_vals.copy_from_host(matrix.values().data(), matrix.values().size());
  }
  if (!x.empty()) {
    d_x.copy_from_host(x.data(), x.size());
  }
  SPARSE_CUDA_CHECK(cudaMemsetAsync(d_y.get(), 0, y.size() * sizeof(T), stream));
  launch_dsl_spmv(schedule, matrix.nrows(), d_rows.get(), d_cols.get(), d_vals.get(),
                  d_x.get(), d_y.get(), stream);
  SPARSE_CUDA_CHECK(cudaStreamSynchronize(stream));
  d_y.copy_to_host(y.data(), y.size());
}

template void launch_dsl_spmv<float>(DslSpmvSchedule, Index, const Index*, const Index*,
                                     const float*, const float*, float*, cudaStream_t);
template void launch_dsl_spmv<double>(DslSpmvSchedule, Index, const Index*, const Index*,
                                      const double*, const double*, double*, cudaStream_t);
template void cuda_dsl_spmv_host<float>(DslSpmvSchedule, const CsrMatrix<float>&,
                                        const std::vector<float>&, std::vector<float>&,
                                        cudaStream_t);
template void cuda_dsl_spmv_host<double>(DslSpmvSchedule, const CsrMatrix<double>&,
                                         const std::vector<double>&, std::vector<double>&,
                                         cudaStream_t);

}  // namespace sparse

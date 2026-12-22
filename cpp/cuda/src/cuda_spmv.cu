#include "sparse/types.hpp"
#include "generated_spmv.cuh"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmv.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/exception.hpp"
#include "sparse/matrix_stats.hpp"

#include <cstdint>
#include <limits>

namespace sparse {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = 4;
constexpr int kWarpSize = 32;
constexpr int kShortRowLanes = 8;

template <typename T>
__global__ void spmv_thread_per_row_kernel(Index nrows, const Index* __restrict__ row_offsets,
                                           const Index* __restrict__ col_indices,
                                           const T* __restrict__ values,
                                           const T* __restrict__ x, T* __restrict__ y) {
  const unsigned long long linear =
      static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
      static_cast<unsigned long long>(threadIdx.x);
  if (linear >= static_cast<unsigned long long>(nrows)) {
    return;
  }
  const Index row = static_cast<Index>(linear);
  const Index start = row_offsets[row];
  const Index end = row_offsets[row + 1];
  T sum = T(0);
  for (Index k = start; k < end; ++k) {
    sum += values[k] * x[col_indices[k]];
  }
  y[row] = sum;
}

template <typename T>
__device__ T warp_reduce_sum(T value) {
  const unsigned mask = 0xffffffffu;
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset);
  }
  return value;
}

template <typename T>
__global__ void spmv_warp_per_row_kernel(Index nrows, const Index* __restrict__ row_offsets,
                                         const Index* __restrict__ col_indices,
                                         const T* __restrict__ values,
                                         const T* __restrict__ x, T* __restrict__ y) {
  const unsigned long long global_thread =
      static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
      static_cast<unsigned long long>(threadIdx.x);
  const unsigned long long row_u = global_thread / static_cast<unsigned long long>(kWarpSize);
  const int lane = static_cast<int>(threadIdx.x & (kWarpSize - 1));
  if (row_u >= static_cast<unsigned long long>(nrows)) {
    return;
  }
  const Index row = static_cast<Index>(row_u);

  const Index start = row_offsets[row];
  const Index end = row_offsets[row + 1];
  T sum = T(0);
  for (unsigned long long k = static_cast<unsigned long long>(start) +
                              static_cast<unsigned long long>(lane);
       k < static_cast<unsigned long long>(end);
       k += static_cast<unsigned long long>(kWarpSize)) {
    sum += values[k] * x[col_indices[k]];
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) {
    y[row] = sum;
  }
}

// Four rows share a warp. Each row is reduced by 8 lanes. This mapping is
// intended for short rows, where a full warp per row would leave most lanes idle.
template <typename T>
__global__ void spmv_short_rows_kernel(Index nrows, const Index* __restrict__ row_offsets,
                                       const Index* __restrict__ col_indices,
                                       const T* __restrict__ values,
                                       const T* __restrict__ x, T* __restrict__ y) {
  const unsigned long long global_thread =
      static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
      static_cast<unsigned long long>(threadIdx.x);
  const unsigned long long row_u =
      global_thread / static_cast<unsigned long long>(kShortRowLanes);
  const int lane = static_cast<int>(threadIdx.x % kShortRowLanes);
  const bool active = row_u < static_cast<unsigned long long>(nrows);
  T sum = T(0);
  Index row = 0;
  if (active) {
    row = static_cast<Index>(row_u);
    const Index start = row_offsets[row];
    const Index end = row_offsets[row + 1];
    for (unsigned long long k = static_cast<unsigned long long>(start) +
                                static_cast<unsigned long long>(lane);
         k < static_cast<unsigned long long>(end);
         k += static_cast<unsigned long long>(kShortRowLanes)) {
      sum += values[k] * x[col_indices[k]];
    }
  }
  const unsigned mask = 0xffffffffu;
  for (int offset = kShortRowLanes / 2; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(mask, sum, offset, kShortRowLanes);
  }
  if (active && lane == 0) {
    y[row] = sum;
  }
}

int grid_size(long long items, int block) {
  if (items <= 0) {
    return 0;
  }
  const long long blocks = (items + static_cast<long long>(block) - 1) / static_cast<long long>(block);
  if (blocks > static_cast<long long>(std::numeric_limits<int>::max())) {
    throw SparseError("CUDA grid dimension exceeds the 32-bit launch range");
  }
  return static_cast<int>(blocks);
}

void check_warp_launch_range(Index nrows) {
  const long long threads_needed =
      static_cast<long long>(nrows) * static_cast<long long>(kWarpSize);
  if (threads_needed < static_cast<long long>(nrows)) {
    throw SparseError("warp-per-row launch overflows the thread index range");
  }
  (void)grid_size(static_cast<long long>(nrows), kWarpsPerBlock);
}

void check_lane_launch_range(Index nrows, int lanes) {
  const long long threads_needed = static_cast<long long>(nrows) * static_cast<long long>(lanes);
  if (threads_needed < static_cast<long long>(nrows)) {
    throw SparseError("short-row launch overflows the thread index range");
  }
  (void)grid_size(threads_needed, kThreadsPerBlock);
}

}  // namespace

Backend resolve_cuda_backend(Backend backend, const MatrixStats& stats) {
  if (backend == Backend::CudaAdaptive) {
    return select_adaptive_backend(stats);
  }
  return backend;
}

template <typename T>
void launch_spmv_thread_per_row(Index nrows, const Index* row_offsets,
                                const Index* col_indices, const T* values, const T* x,
                                T* y, cudaStream_t stream) {
  if (nrows == 0) {
    return;
  }
  const int blocks = grid_size(nrows, kThreadsPerBlock);
  spmv_thread_per_row_kernel<T>
      <<<blocks, kThreadsPerBlock, 0, stream>>>(nrows, row_offsets, col_indices, values, x, y);
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_spmv_warp_per_row(Index nrows, const Index* row_offsets,
                              const Index* col_indices, const T* values, const T* x, T* y,
                              cudaStream_t stream) {
  if (nrows == 0) {
    return;
  }
  check_warp_launch_range(nrows);
  const int threads = kWarpsPerBlock * kWarpSize;
  const int blocks = grid_size(static_cast<long long>(nrows), kWarpsPerBlock);
  spmv_warp_per_row_kernel<T>
      <<<blocks, threads, 0, stream>>>(nrows, row_offsets, col_indices, values, x, y);
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_spmv_short_rows(Index nrows, const Index* row_offsets,
                            const Index* col_indices, const T* values, const T* x, T* y,
                            cudaStream_t stream) {
  if (nrows == 0) {
    return;
  }
  check_lane_launch_range(nrows, kShortRowLanes);
  const long long threads_needed =
      static_cast<long long>(nrows) * static_cast<long long>(kShortRowLanes);
  const int blocks = grid_size(threads_needed, kThreadsPerBlock);
  spmv_short_rows_kernel<T>
      <<<blocks, kThreadsPerBlock, 0, stream>>>(nrows, row_offsets, col_indices, values, x, y);
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_spmv_generated(Backend backend, Index nrows, const Index* row_offsets,
                           const Index* col_indices, const T* values, const T* x, T* y,
                           cudaStream_t stream) {
  if (nrows == 0) {
    return;
  }
  if (backend == Backend::CudaGeneratedLpr8) {
    check_lane_launch_range(nrows, generated::k_lpr8_lanes);
    const long long threads_needed =
        static_cast<long long>(nrows) * generated::k_lpr8_lanes;
    const int blocks = grid_size(threads_needed, generated::k_lpr8_block);
    generated::generated_spmv_lpr8<T><<<blocks, generated::k_lpr8_block, 0, stream>>>(
        nrows, row_offsets, col_indices, values, x, y);
  } else if (backend == Backend::CudaGeneratedLpr16) {
    check_lane_launch_range(nrows, generated::k_lpr16_lanes);
    const long long threads_needed =
        static_cast<long long>(nrows) * generated::k_lpr16_lanes;
    const int blocks = grid_size(threads_needed, generated::k_lpr16_block);
    generated::generated_spmv_lpr16<T><<<blocks, generated::k_lpr16_block, 0, stream>>>(
        nrows, row_offsets, col_indices, values, x, y);
  } else {
    throw SparseError("launch_spmv_generated requires a generated backend");
  }
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_resolved_backend(Backend backend, Index nrows, const Index* rows,
                             const Index* cols, const T* vals, const T* x, T* y,
                             cudaStream_t stream) {
  if (backend == Backend::CudaThreadPerRow) {
    launch_spmv_thread_per_row(nrows, rows, cols, vals, x, y, stream);
  } else if (backend == Backend::CudaWarpPerRow) {
    launch_spmv_warp_per_row(nrows, rows, cols, vals, x, y, stream);
  } else if (backend == Backend::CudaShortRows) {
    launch_spmv_short_rows(nrows, rows, cols, vals, x, y, stream);
  } else if (backend == Backend::CudaGeneratedLpr8 ||
             backend == Backend::CudaGeneratedLpr16) {
    launch_spmv_generated(backend, nrows, rows, cols, vals, x, y, stream);
  } else {
    throw SparseError("unsupported custom CUDA backend");
  }
}

template <typename T>
void cuda_spmv_host(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
                    std::vector<T>& y, cudaStream_t stream) {
  matrix.validate();
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("cuda_spmv_host: x length must equal ncols");
  }
  if (!x.empty() && !y.empty() && x.data() == y.data()) {
    throw SparseError("cuda_spmv_host: aliased x and y buffers are unsupported");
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

  const Backend resolved = resolve_cuda_backend(backend, characterize_csr(matrix));
  if (resolved == Backend::Cusparse) {
    if (matrix.nnz() == 0) {
      // cuSPARSE CSR SpMV is skipped for a structurally empty matrix. The
      // device output is already zero, which is the defined SpMV result.
    } else {
      CusparseHandle handle;
      CusparseCsrSpmv<T> plan(handle, matrix.nrows(), matrix.ncols(), matrix.nnz(),
                              d_rows.get(), d_cols.get(), d_vals.get());
      plan.multiply(d_x.get(), d_y.get(), stream);
    }
  } else {
    launch_resolved_backend(resolved, matrix.nrows(), d_rows.get(), d_cols.get(),
                            d_vals.get(), d_x.get(), d_y.get(), stream);
  }

  SPARSE_CUDA_CHECK(cudaStreamSynchronize(stream));
  d_y.copy_to_host(y.data(), y.size());
}

template void launch_spmv_thread_per_row<float>(Index, const Index*, const Index*,
                                                const float*, const float*, float*,
                                                cudaStream_t);
template void launch_spmv_thread_per_row<double>(Index, const Index*, const Index*,
                                                 const double*, const double*, double*,
                                                 cudaStream_t);
template void launch_spmv_warp_per_row<float>(Index, const Index*, const Index*,
                                              const float*, const float*, float*,
                                              cudaStream_t);
template void launch_spmv_warp_per_row<double>(Index, const Index*, const Index*,
                                               const double*, const double*, double*,
                                               cudaStream_t);
template void launch_spmv_short_rows<float>(Index, const Index*, const Index*,
                                            const float*, const float*, float*,
                                            cudaStream_t);
template void launch_spmv_short_rows<double>(Index, const Index*, const Index*,
                                             const double*, const double*, double*,
                                             cudaStream_t);
template void launch_spmv_generated<float>(Backend, Index, const Index*, const Index*,
                                           const float*, const float*, float*,
                                           cudaStream_t);
template void launch_spmv_generated<double>(Backend, Index, const Index*, const Index*,
                                            const double*, const double*, double*,
                                            cudaStream_t);
template void cuda_spmv_host<float>(Backend, const CsrMatrix<float>&, const std::vector<float>&,
                                    std::vector<float>&, cudaStream_t);
template void cuda_spmv_host<double>(Backend, const CsrMatrix<double>&,
                                     const std::vector<double>&, std::vector<double>&,
                                     cudaStream_t);

}  // namespace sparse

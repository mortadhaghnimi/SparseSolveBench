#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmv.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/exception.hpp"

#include <cstdint>
#include <limits>

namespace sparse {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = 4;
constexpr int kWarpSize = 32;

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
  // Warps are aligned to rows, so this exit is warp-uniform and safe for the
  // subsequent full-mask shuffle reduction.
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
  // One warp owns one row, so the linear thread index is nrows * 32.
  if (threads_needed < static_cast<long long>(nrows)) {
    throw SparseError("warp-per-row launch overflows the thread index range");
  }
  (void)grid_size(static_cast<long long>(nrows), kWarpsPerBlock);
}

}  // namespace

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
void cuda_spmv_host(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
                    std::vector<T>& y) {
  matrix.validate();
  if (x.size() != static_cast<std::size_t>(matrix.ncols())) {
    throw SparseError("cuda_spmv_host: x length must equal ncols");
  }
  y.assign(static_cast<std::size_t>(matrix.nrows()), T(0));
  if (matrix.nrows() == 0 || matrix.nnz() == 0) {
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
  SPARSE_CUDA_CHECK(cudaMemset(d_y.get(), 0, y.size() * sizeof(T)));

  if (backend == Backend::CudaThreadPerRow) {
    launch_spmv_thread_per_row(matrix.nrows(), d_rows.get(), d_cols.get(), d_vals.get(),
                               d_x.get(), d_y.get());
  } else if (backend == Backend::CudaWarpPerRow) {
    launch_spmv_warp_per_row(matrix.nrows(), d_rows.get(), d_cols.get(), d_vals.get(),
                             d_x.get(), d_y.get());
  } else if (backend == Backend::Cusparse) {
    CusparseHandle handle;
    CusparseCsrSpmv<T> plan(handle, matrix.nrows(), matrix.ncols(), matrix.nnz(),
                            d_rows.get(), d_cols.get(), d_vals.get());
    plan.multiply(d_x.get(), d_y.get());
  } else {
    throw SparseError("cuda_spmv_host requires a GPU backend");
  }

  SPARSE_CUDA_CHECK(cudaDeviceSynchronize());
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
template void cuda_spmv_host<float>(Backend, const CsrMatrix<float>&, const std::vector<float>&,
                                    std::vector<float>&);
template void cuda_spmv_host<double>(Backend, const CsrMatrix<double>&,
                                     const std::vector<double>&, std::vector<double>&);

}  // namespace sparse

#include "sparse/cpu_spmm.hpp"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmm.hpp"
#include "sparse/exception.hpp"

#include <limits>

namespace sparse {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;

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

template <typename T>
__global__ void spmm_thread_per_row_kernel(Index nrows, Index width, Index ldb, Index ldc,
                                           const Index* __restrict__ row_offsets,
                                           const Index* __restrict__ col_indices,
                                           const T* __restrict__ values,
                                           const T* __restrict__ dense_b,
                                           T* __restrict__ dense_c) {
  const unsigned long long linear =
      static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
      static_cast<unsigned long long>(threadIdx.x);
  if (linear >= static_cast<unsigned long long>(nrows)) {
    return;
  }
  const Index row = static_cast<Index>(linear);
  const Index start = row_offsets[row];
  const Index end = row_offsets[row + 1];
  for (Index f = 0; f < width; ++f) {
    T sum = T(0);
    for (Index k = start; k < end; ++k) {
      const Index col = col_indices[k];
      sum += values[k] * dense_b[static_cast<std::size_t>(col) * static_cast<std::size_t>(ldb) +
                                 static_cast<std::size_t>(f)];
    }
    dense_c[static_cast<std::size_t>(row) * static_cast<std::size_t>(ldc) +
            static_cast<std::size_t>(f)] = sum;
  }
}

template <typename T>
__global__ void spmm_warp_per_row_kernel(Index nrows, Index width, Index ldb, Index ldc,
                                         const Index* __restrict__ row_offsets,
                                         const Index* __restrict__ col_indices,
                                         const T* __restrict__ values,
                                         const T* __restrict__ dense_b,
                                         T* __restrict__ dense_c) {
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
  const unsigned mask = 0xffffffffu;
  for (Index f = 0; f < width; ++f) {
    T sum = T(0);
    for (unsigned long long k = static_cast<unsigned long long>(start) +
                                static_cast<unsigned long long>(lane);
         k < static_cast<unsigned long long>(end); k += static_cast<unsigned long long>(kWarpSize)) {
      const Index col = col_indices[k];
      sum += values[k] * dense_b[static_cast<std::size_t>(col) * static_cast<std::size_t>(ldb) +
                                 static_cast<std::size_t>(f)];
    }
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(mask, sum, offset);
    }
    if (lane == 0) {
      dense_c[static_cast<std::size_t>(row) * static_cast<std::size_t>(ldc) +
              static_cast<std::size_t>(f)] = sum;
    }
  }
}

// One lane computes Tile consecutive output columns of one row. Lanes that share a
// row are adjacent, so a warp reads contiguous stretches of B, and each lane loads
// col_indices[k] and values[k] once for all of its Tile columns.
template <int Tile, typename T>
__global__ void spmm_tiled_columns_kernel(unsigned lanes, unsigned tiles_per_row, Index width,
                                          Index ldb, Index ldc,
                                          const Index* __restrict__ row_offsets,
                                          const Index* __restrict__ col_indices,
                                          const T* __restrict__ values,
                                          const T* __restrict__ dense_b,
                                          T* __restrict__ dense_c) {
  // The launcher guarantees that lanes, rounded up to a full block, fits in 32 bits.
  const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= lanes) {
    return;
  }
  const unsigned row = lane / tiles_per_row;
  const Index first = static_cast<Index>(lane - row * tiles_per_row) * Tile;
  const Index columns = width - first;
  const Index start = row_offsets[row];
  const Index end = row_offsets[row + 1];
  T sum[Tile];
  for (int t = 0; t < Tile; ++t) {
    sum[t] = T(0);
  }
  if (columns >= Tile) {
    for (Index k = start; k < end; ++k) {
      const T value = values[k];
      const T* b = dense_b + static_cast<std::size_t>(col_indices[k]) *
                                 static_cast<std::size_t>(ldb) + first;
#pragma unroll
      for (int t = 0; t < Tile; ++t) {
        sum[t] += value * b[t];
      }
    }
  } else {
    for (Index k = start; k < end; ++k) {
      const T value = values[k];
      const T* b = dense_b + static_cast<std::size_t>(col_indices[k]) *
                                 static_cast<std::size_t>(ldb) + first;
#pragma unroll
      for (int t = 0; t < Tile; ++t) {
        if (t < columns) {
          sum[t] += value * b[t];
        }
      }
    }
  }
  T* c = dense_c + static_cast<std::size_t>(row) * static_cast<std::size_t>(ldc) + first;
#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    if (t < columns) {
      c[t] = sum[t];
    }
  }
}

}  // namespace

template <typename T>
void launch_spmm_thread_per_row(Index nrows, Index width, Index ldb, Index ldc,
                                const Index* row_offsets, const Index* col_indices,
                                const T* values, const T* dense_b, T* dense_c,
                                cudaStream_t stream) {
  validate_spmm_layout(0, nrows, width, ldb, ldc);
  if (dense_b != nullptr && dense_c != nullptr && dense_b == dense_c) {
    throw SparseError("launch_spmm_thread_per_row: aliased B and C buffers are unsupported");
  }
  if (nrows == 0) {
    return;
  }
  const int blocks = grid_size(nrows, kThreadsPerBlock);
  spmm_thread_per_row_kernel<T><<<blocks, kThreadsPerBlock, 0, stream>>>(
      nrows, width, ldb, ldc, row_offsets, col_indices, values, dense_b, dense_c);
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_spmm_warp_per_row(Index nrows, Index width, Index ldb, Index ldc,
                              const Index* row_offsets, const Index* col_indices,
                              const T* values, const T* dense_b, T* dense_c,
                              cudaStream_t stream) {
  validate_spmm_layout(0, nrows, width, ldb, ldc);
  if (dense_b != nullptr && dense_c != nullptr && dense_b == dense_c) {
    throw SparseError("launch_spmm_warp_per_row: aliased B and C buffers are unsupported");
  }
  if (nrows == 0) {
    return;
  }
  const int threads = kWarpsPerBlock * kWarpSize;
  const int blocks = grid_size(static_cast<long long>(nrows), kWarpsPerBlock);
  spmm_warp_per_row_kernel<T><<<blocks, threads, 0, stream>>>(
      nrows, width, ldb, ldc, row_offsets, col_indices, values, dense_b, dense_c);
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_spmm_tiled_columns(Index nrows, Index width, Index ldb, Index ldc, Index tile,
                               const Index* row_offsets, const Index* col_indices,
                               const T* values, const T* dense_b, T* dense_c,
                               cudaStream_t stream) {
  validate_spmm_layout(0, nrows, width, ldb, ldc);
  if (tile != 1 && tile != 4 && tile != 8) {
    throw SparseError("launch_spmm_tiled_columns: tile must be 1, 4 or 8");
  }
  if (dense_b != nullptr && dense_c != nullptr && dense_b == dense_c) {
    throw SparseError("launch_spmm_tiled_columns: aliased B and C buffers are unsupported");
  }
  if (nrows == 0) {
    return;
  }
  const unsigned tiles_per_row =
      (static_cast<unsigned>(width) + static_cast<unsigned>(tile) - 1u) /
      static_cast<unsigned>(tile);
  const unsigned long long lanes =
      static_cast<unsigned long long>(nrows) * static_cast<unsigned long long>(tiles_per_row);
  if (lanes > static_cast<unsigned long long>(std::numeric_limits<unsigned>::max()) -
                  kThreadsPerBlock) {
    throw SparseError("launch_spmm_tiled_columns: nrows * tiles exceeds the 32-bit lane range");
  }
  const int blocks = grid_size(static_cast<long long>(lanes), kThreadsPerBlock);
  const unsigned lane_count = static_cast<unsigned>(lanes);
  if (tile == 1) {
    spmm_tiled_columns_kernel<1, T><<<blocks, kThreadsPerBlock, 0, stream>>>(
        lane_count, tiles_per_row, width, ldb, ldc, row_offsets, col_indices, values, dense_b,
        dense_c);
  } else if (tile == 4) {
    spmm_tiled_columns_kernel<4, T><<<blocks, kThreadsPerBlock, 0, stream>>>(
        lane_count, tiles_per_row, width, ldb, ldc, row_offsets, col_indices, values, dense_b,
        dense_c);
  } else {
    spmm_tiled_columns_kernel<8, T><<<blocks, kThreadsPerBlock, 0, stream>>>(
        lane_count, tiles_per_row, width, ldb, ldc, row_offsets, col_indices, values, dense_b,
        dense_c);
  }
  SPARSE_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_spmm(SpmmSchedule schedule, Index nrows, Index width, Index ldb, Index ldc,
                 const Index* row_offsets, const Index* col_indices, const T* values,
                 const T* dense_b, T* dense_c, cudaStream_t stream) {
  switch (schedule) {
    case SpmmSchedule::ThreadPerRow:
      launch_spmm_thread_per_row(nrows, width, ldb, ldc, row_offsets, col_indices, values,
                                 dense_b, dense_c, stream);
      return;
    case SpmmSchedule::WarpPerRow:
      launch_spmm_warp_per_row(nrows, width, ldb, ldc, row_offsets, col_indices, values,
                               dense_b, dense_c, stream);
      return;
    case SpmmSchedule::TiledColumns1:
    case SpmmSchedule::TiledColumns4:
    case SpmmSchedule::TiledColumns8:
      launch_spmm_tiled_columns(nrows, width, ldb, ldc, spmm_tile_columns(schedule),
                                row_offsets, col_indices, values, dense_b, dense_c, stream);
      return;
  }
  throw SparseError("unsupported SpMM schedule");
}

template <typename T>
void cuda_spmm_host(SpmmSchedule schedule, const CsrMatrix<T>& matrix,
                    const std::vector<T>& dense_b, Index width, std::vector<T>& dense_c,
                    cudaStream_t stream) {
  matrix.validate();
  validate_spmm_layout(matrix.ncols(), matrix.nrows(), width, width, width);
  if (dense_b.size() != static_cast<std::size_t>(matrix.ncols()) *
                            static_cast<std::size_t>(width)) {
    throw SparseError("cuda_spmm_host: B size must equal ncols * width");
  }
  if (!dense_b.empty() && !dense_c.empty() && dense_b.data() == dense_c.data()) {
    throw SparseError("cuda_spmm_host: aliased B and C buffers are unsupported");
  }
  dense_c.assign(static_cast<std::size_t>(matrix.nrows()) * static_cast<std::size_t>(width),
                 T(0));
  if (matrix.nrows() == 0) {
    return;
  }

  DeviceBuffer<Index> d_rows(matrix.row_offsets().size());
  DeviceBuffer<Index> d_cols(matrix.col_indices().size());
  DeviceBuffer<T> d_vals(matrix.values().size());
  DeviceBuffer<T> d_b(dense_b.size());
  DeviceBuffer<T> d_c(dense_c.size());
  d_rows.copy_from_host(matrix.row_offsets().data(), matrix.row_offsets().size());
  if (!matrix.col_indices().empty()) {
    d_cols.copy_from_host(matrix.col_indices().data(), matrix.col_indices().size());
    d_vals.copy_from_host(matrix.values().data(), matrix.values().size());
  }
  if (!dense_b.empty()) {
    d_b.copy_from_host(dense_b.data(), dense_b.size());
  }
  SPARSE_CUDA_CHECK(cudaMemsetAsync(d_c.get(), 0, dense_c.size() * sizeof(T), stream));
  launch_spmm(schedule, matrix.nrows(), width, width, width, d_rows.get(), d_cols.get(),
              d_vals.get(), d_b.get(), d_c.get(), stream);
  SPARSE_CUDA_CHECK(cudaStreamSynchronize(stream));
  d_c.copy_to_host(dense_c.data(), dense_c.size());
}

template void launch_spmm_thread_per_row<float>(Index, Index, Index, Index, const Index*,
                                                const Index*, const float*, const float*,
                                                float*, cudaStream_t);
template void launch_spmm_thread_per_row<double>(Index, Index, Index, Index, const Index*,
                                                 const Index*, const double*, const double*,
                                                 double*, cudaStream_t);
template void launch_spmm_warp_per_row<float>(Index, Index, Index, Index, const Index*,
                                              const Index*, const float*, const float*, float*,
                                              cudaStream_t);
template void launch_spmm_warp_per_row<double>(Index, Index, Index, Index, const Index*,
                                               const Index*, const double*, const double*,
                                               double*, cudaStream_t);
template void launch_spmm_tiled_columns<float>(Index, Index, Index, Index, Index, const Index*,
                                               const Index*, const float*, const float*,
                                               float*, cudaStream_t);
template void launch_spmm<float>(SpmmSchedule, Index, Index, Index, Index, const Index*,
                                 const Index*, const float*, const float*, float*, cudaStream_t);
template void launch_spmm_tiled_columns<double>(Index, Index, Index, Index, Index, const Index*,
                                               const Index*, const double*, const double*,
                                               double*, cudaStream_t);
template void launch_spmm<double>(SpmmSchedule, Index, Index, Index, Index, const Index*,
                                 const Index*, const double*, const double*, double*, cudaStream_t);
template void cuda_spmm_host<float>(SpmmSchedule, const CsrMatrix<float>&,
                                    const std::vector<float>&, Index, std::vector<float>&,
                                    cudaStream_t);
template void cuda_spmm_host<double>(SpmmSchedule, const CsrMatrix<double>&,
                                     const std::vector<double>&, Index, std::vector<double>&,
                                     cudaStream_t);

}  // namespace sparse

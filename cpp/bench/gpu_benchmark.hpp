#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/types.hpp"

#include <string>
#include <vector>

namespace sparse {

struct TimingStats {
  double median_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
};

struct BenchmarkRecord {
  std::string device;
  std::string implementation;
  std::string precision;
  std::string matrix_name;
  Index nrows = 0;
  Index ncols = 0;
  Index nnz = 0;
  int warmup = 0;
  int repeats = 0;
  TimingStats matrix_h2d;
  TimingStats h2d;
  TimingStats kernel;
  TimingStats d2h;
  TimingStats end_to_end;
};

TimingStats summarize_timings(std::vector<double> samples_ms);

template <typename T>
BenchmarkRecord benchmark_cpu_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                                  const std::string& matrix_name, int warmup, int repeats);

#ifdef SPARSE_HAS_CUDA
template <typename T>
BenchmarkRecord benchmark_gpu_spmv(Backend backend, const CsrMatrix<T>& matrix,
                                  const std::vector<T>& x, const std::string& matrix_name,
                                  int warmup, int repeats);
#endif

}  // namespace sparse

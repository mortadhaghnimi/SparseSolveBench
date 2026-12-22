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
  double mean_ms = 0.0;
  double stddev_ms = 0.0;
  double p25_ms = 0.0;
  double p75_ms = 0.0;
  int samples = 0;
};

struct CorrectnessReport {
  bool checked = false;
  bool passed = false;
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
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
  CorrectnessReport correctness;

  // CUDA events around the SpMV kernel/API only. Matrix and vectors are resident.
  TimingStats kernel_event;

  // Host wall clock, cudaDeviceSynchronize included.
  // resident_wall: repeated SpMV with matrix and vectors already on device.
  TimingStats resident_wall;
  // per_call_wall: H2D(x) + SpMV + D2H(y), matrix resident, setup excluded.
  TimingStats per_call_wall;
  // oneshot_wall: allocate, upload matrix, optional cuSPARSE setup, H2D(x),
  // SpMV, D2H(y). Repeated from a cold start each trial.
  TimingStats oneshot_wall;

  // Optional CUDA-event transfer timings for the per-call path.
  TimingStats h2d_event;
  TimingStats d2h_event;
};

TimingStats summarize_timings(std::vector<double> samples_ms);

struct CpuBenchmarkOptions {
  CpuComputeKind kind = CpuComputeKind::Reference;
  int threads = 1;
};

template <typename T>
CorrectnessReport verify_against_cpu(Backend backend, const CsrMatrix<T>& matrix,
                                     const std::vector<T>& x);

template <typename T>
BenchmarkRecord benchmark_cpu_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                                  const std::string& matrix_name, int warmup, int repeats);

template <typename T>
BenchmarkRecord benchmark_cpu_compute(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                                     const std::string& matrix_name, int warmup, int repeats,
                                     CpuComputeKind kind, int threads);

#ifdef SPARSE_HAS_CUDA
template <typename T>
BenchmarkRecord benchmark_gpu_spmv(Backend backend, const CsrMatrix<T>& matrix,
                                  const std::vector<T>& x, const std::string& matrix_name,
                                  int warmup, int repeats);
#endif

}  // namespace sparse

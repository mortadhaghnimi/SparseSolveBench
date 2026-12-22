#include "gpu_benchmark.hpp"

#include "sparse/backend.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/exception.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

namespace sparse {

TimingStats summarize_timings(std::vector<double> samples_ms) {
  if (samples_ms.empty()) {
    throw SparseError("summarize_timings: no samples");
  }
  std::sort(samples_ms.begin(), samples_ms.end());
  TimingStats stats;
  stats.min_ms = samples_ms.front();
  stats.max_ms = samples_ms.back();
  const std::size_t n = samples_ms.size();
  if (n % 2 == 1) {
    stats.median_ms = samples_ms[n / 2];
  } else {
    stats.median_ms = 0.5 * (samples_ms[n / 2 - 1] + samples_ms[n / 2]);
  }
  return stats;
}

template <typename T>
BenchmarkRecord benchmark_cpu_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                                  const std::string& matrix_name, int warmup, int repeats) {
  if (warmup < 0 || repeats < 1) {
    throw SparseError("benchmark_cpu_spmv: warmup must be >= 0 and repeats >= 1");
  }
  std::vector<T> y;
  for (int i = 0; i < warmup; ++i) {
    cpu_spmv(matrix, x, y);
  }

  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    cpu_spmv(matrix, x, y);
    const auto stop = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    samples.push_back(ms);
  }

  BenchmarkRecord record;
  record.device = host_cpu_name();
  record.implementation = "cpu";
  record.precision = precision_name<T>();
  record.matrix_name = matrix_name;
  record.nrows = matrix.nrows();
  record.ncols = matrix.ncols();
  record.nnz = matrix.nnz();
  record.warmup = warmup;
  record.repeats = repeats;
  record.kernel = summarize_timings(samples);
  record.end_to_end = record.kernel;
  record.h2d = {};
  record.d2h = {};
  return record;
}

template BenchmarkRecord benchmark_cpu_spmv<float>(const CsrMatrix<float>&,
                                                   const std::vector<float>&,
                                                   const std::string&, int, int);
template BenchmarkRecord benchmark_cpu_spmv<double>(const CsrMatrix<double>&,
                                                    const std::vector<double>&,
                                                    const std::string&, int, int);

}  // namespace sparse

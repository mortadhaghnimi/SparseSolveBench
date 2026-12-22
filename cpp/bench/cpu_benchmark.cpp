#include "gpu_benchmark.hpp"

#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/cpu_compute.hpp"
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
  TimingStats stats;
  stats.samples = static_cast<int>(samples_ms.size());
  stats.min_ms = *std::min_element(samples_ms.begin(), samples_ms.end());
  stats.max_ms = *std::max_element(samples_ms.begin(), samples_ms.end());
  const double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
  stats.mean_ms = sum / static_cast<double>(samples_ms.size());
  double sq = 0.0;
  for (double sample : samples_ms) {
    const double delta = sample - stats.mean_ms;
    sq += delta * delta;
  }
  stats.stddev_ms =
      (samples_ms.size() > 1)
          ? std::sqrt(sq / static_cast<double>(samples_ms.size() - 1))
          : 0.0;

  std::sort(samples_ms.begin(), samples_ms.end());
  const std::size_t n = samples_ms.size();
  if (n % 2 == 1) {
    stats.median_ms = samples_ms[n / 2];
  } else {
    stats.median_ms = 0.5 * (samples_ms[n / 2 - 1] + samples_ms[n / 2]);
  }
  auto percentile = [&](double p) {
    if (n == 1) {
      return samples_ms[0];
    }
    const double idx = p * static_cast<double>(n - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, n - 1);
    const double frac = idx - static_cast<double>(lo);
    return samples_ms[lo] * (1.0 - frac) + samples_ms[hi] * frac;
  };
  stats.p25_ms = percentile(0.25);
  stats.p75_ms = percentile(0.75);
  return stats;
}

template <typename T>
CorrectnessReport verify_against_cpu(Backend backend, const CsrMatrix<T>& matrix,
                                     const std::vector<T>& x) {
  const auto y_cpu = cpu_spmv(matrix, x);
  std::vector<T> y_candidate;
  spmv(backend, matrix, x, y_candidate);
  T atol = T(0);
  T rtol = T(0);
  default_spmv_tolerances(&atol, &rtol);
  const auto report = compare_spmv(matrix, x, y_cpu, y_candidate, atol, rtol);
  CorrectnessReport out;
  out.checked = true;
  out.passed = report.passed;
  out.max_abs_error = static_cast<double>(report.max_abs);
  out.max_rel_error = static_cast<double>(report.max_rel);
  if (!report.passed) {
    throw SparseError(std::string("correctness check failed for ") + backend_name(backend) +
                      ": " + format_error_report(report));
  }
  return out;
}

template <typename T>
BenchmarkRecord benchmark_cpu_spmv(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                                  const std::string& matrix_name, int warmup, int repeats) {
  if (warmup < 0 || repeats < 1) {
    throw SparseError("benchmark_cpu_spmv: warmup must be >= 0 and repeats >= 1");
  }
  const CorrectnessReport correctness = verify_against_cpu(Backend::Cpu, matrix, x);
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
    samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
  }

  BenchmarkRecord record;
  record.device = host_cpu_name();
  record.implementation = "cpu_reference";
  record.precision = precision_name<T>();
  record.matrix_name = matrix_name;
  record.nrows = matrix.nrows();
  record.ncols = matrix.ncols();
  record.nnz = matrix.nnz();
  record.warmup = warmup;
  record.repeats = repeats;
  record.correctness = correctness;
  const TimingStats stats = summarize_timings(samples);
  record.kernel_event = stats;
  record.resident_wall = stats;
  record.per_call_wall = stats;
  record.oneshot_wall = stats;
  return record;
}

template <typename T>
CorrectnessReport verify_compute_against_reference(CpuComputeKind kind,
                                                   const CsrMatrix<T>& matrix,
                                                   const std::vector<T>& x) {
  const auto y_ref = cpu_spmv(matrix, x);
  std::vector<T> y_candidate;
  cpu_spmv_compute(kind, matrix, x, y_candidate);
  T atol = T(0);
  T rtol = T(0);
  default_spmv_tolerances(&atol, &rtol);
  const auto report = compare_spmv(matrix, x, y_ref, y_candidate, atol, rtol);
  CorrectnessReport out;
  out.checked = true;
  out.passed = report.passed;
  out.max_abs_error = static_cast<double>(report.max_abs);
  out.max_rel_error = static_cast<double>(report.max_rel);
  if (!report.passed) {
    throw SparseError(std::string("correctness check failed for ") + cpu_compute_name(kind) +
                      ": " + format_error_report(report));
  }
  return out;
}

template <typename T>
BenchmarkRecord benchmark_cpu_compute(const CsrMatrix<T>& matrix, const std::vector<T>& x,
                                     const std::string& matrix_name, int warmup, int repeats,
                                     CpuComputeKind kind, int threads) {
  if (warmup < 0 || repeats < 1) {
    throw SparseError("benchmark_cpu_compute: warmup must be >= 0 and repeats >= 1");
  }
  if (kind == CpuComputeKind::Reference) {
    return benchmark_cpu_spmv(matrix, x, matrix_name, warmup, repeats);
  }
  set_cpu_thread_count(kind == CpuComputeKind::OpenMP ? threads : 1);

  const CorrectnessReport correctness = verify_compute_against_reference(kind, matrix, x);
  std::vector<T> y;
  prepare_cpu_compute(matrix, x, y);
  for (int i = 0; i < warmup; ++i) {
    if (kind == CpuComputeKind::OpenMP) {
      cpu_spmv_openmp_compute(matrix, x.data(), y.data());
    } else {
      cpu_spmv_serial_compute(matrix, x.data(), y.data());
    }
  }

  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    if (kind == CpuComputeKind::OpenMP) {
      cpu_spmv_openmp_compute(matrix, x.data(), y.data());
    } else {
      cpu_spmv_serial_compute(matrix, x.data(), y.data());
    }
    const auto stop = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
  }

  BenchmarkRecord record;
  record.device = host_cpu_name();
  record.implementation = cpu_compute_name(kind);
  record.precision = precision_name<T>();
  record.matrix_name = matrix_name;
  record.nrows = matrix.nrows();
  record.ncols = matrix.ncols();
  record.nnz = matrix.nnz();
  record.warmup = warmup;
  record.repeats = repeats;
  record.correctness = correctness;
  const TimingStats stats = summarize_timings(samples);
  record.kernel_event = stats;
  record.resident_wall = stats;
  record.per_call_wall = stats;
  record.oneshot_wall = stats;
  return record;
}

template CorrectnessReport verify_against_cpu<float>(Backend, const CsrMatrix<float>&,
                                                     const std::vector<float>&);
template CorrectnessReport verify_against_cpu<double>(Backend, const CsrMatrix<double>&,
                                                      const std::vector<double>&);
template BenchmarkRecord benchmark_cpu_spmv<float>(const CsrMatrix<float>&,
                                                   const std::vector<float>&,
                                                   const std::string&, int, int);
template BenchmarkRecord benchmark_cpu_spmv<double>(const CsrMatrix<double>&,
                                                    const std::vector<double>&,
                                                    const std::string&, int, int);
template BenchmarkRecord benchmark_cpu_compute<float>(const CsrMatrix<float>&,
                                                      const std::vector<float>&,
                                                      const std::string&, int, int,
                                                      CpuComputeKind, int);
template BenchmarkRecord benchmark_cpu_compute<double>(const CsrMatrix<double>&,
                                                       const std::vector<double>&,
                                                       const std::string&, int, int,
                                                       CpuComputeKind, int);

}  // namespace sparse

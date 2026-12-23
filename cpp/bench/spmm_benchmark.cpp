#include "gpu_benchmark.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare_spmm.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"
#include "sparse/matrix_stats.hpp"
#include "sparse/sha256.hpp"

#ifdef SPARSE_HAS_CUDA
#include "sparse/cuda_spmm.hpp"
#include "spmm_gpu_benchmark.hpp"
#endif

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SPARSE_GIT_COMMIT
#define SPARSE_GIT_COMMIT "unknown"
#endif
#ifndef SPARSE_GIT_DIRTY
#define SPARSE_GIT_DIRTY "unknown"
#endif

namespace {

struct Options {
  std::string matrix = "poisson";
  int poisson_n = 32;
  sparse::Index width = 32;
  std::string precision = "fp64";
  std::string impl = "cpu";
  int warmup = 3;
  int repeats = 10;
  unsigned seed = 20261221u;
  std::string run_id = "local";
  std::string csv = "results/spmm/spmm_benchmark.csv";
};

Options parse(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* name) {
      if (i + 1 >= argc) {
        throw sparse::SparseError(std::string("missing value for ") + name);
      }
      return std::string(argv[++i]);
    };
    auto parse_int = [](const std::string& text, const char* name) {
      try {
        std::size_t consumed = 0;
        const int value = std::stoi(text, &consumed);
        if (consumed != text.size()) {
          throw sparse::SparseError(std::string(name) + " must be an integer");
        }
        return value;
      } catch (const std::invalid_argument&) {
        throw sparse::SparseError(std::string(name) + " must be an integer");
      } catch (const std::out_of_range&) {
        throw sparse::SparseError(std::string(name) + " is out of range");
      }
    };
    if (arg == "--poisson") {
      opt.matrix = "poisson";
      opt.poisson_n = parse_int(need("--poisson"), "--poisson");
    } else if (arg == "--bcsstk14") {
      opt.matrix = "bcsstk14";
    } else if (arg == "--width") {
      opt.width = static_cast<sparse::Index>(parse_int(need("--width"), "--width"));
    } else if (arg == "--precision") {
      opt.precision = need("--precision");
    } else if (arg == "--impl") {
      opt.impl = need("--impl");
    } else if (arg == "--warmup") {
      opt.warmup = parse_int(need("--warmup"), "--warmup");
    } else if (arg == "--repeats") {
      opt.repeats = parse_int(need("--repeats"), "--repeats");
    } else if (arg == "--seed") {
      const std::string text = need("--seed");
      try {
        std::size_t consumed = 0;
        opt.seed = static_cast<unsigned>(std::stoul(text, &consumed));
        if (consumed != text.size()) {
          throw sparse::SparseError("--seed must be an integer");
        }
      } catch (const std::invalid_argument&) {
        throw sparse::SparseError("--seed must be an integer");
      } catch (const std::out_of_range&) {
        throw sparse::SparseError("--seed is out of range");
      }
    } else if (arg == "--run-id") {
      opt.run_id = need("--run-id");
    } else if (arg == "--csv") {
      opt.csv = need("--csv");
    } else if (arg == "--help") {
      std::cout << "spmm_benchmark --poisson N|--bcsstk14 --width W --precision fp32|fp64 "
                   "--impl cpu|cuda_thread|cuda_warp|cusparse --seed S --run-id ID --csv PATH\n";
      std::exit(0);
    } else {
      throw sparse::SparseError("unknown argument: " + arg);
    }
  }
  if (opt.poisson_n < 1) {
    throw sparse::SparseError("--poisson must be >= 1");
  }
  if (opt.width < 1) {
    throw sparse::SparseError("--width must be >= 1");
  }
  if (opt.warmup < 0) {
    throw sparse::SparseError("--warmup must be >= 0");
  }
  if (opt.repeats < 1) {
    throw sparse::SparseError("--repeats must be >= 1");
  }
  return opt;
}

template <typename T>
std::vector<T> features(sparse::Index ncols, sparse::Index width, unsigned seed) {
  std::vector<T> values(static_cast<std::size_t>(ncols) * static_cast<std::size_t>(width));
  unsigned state = seed;
  for (T& value : values) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<T>((state % 1000u) / 1000.0);
  }
  return values;
}

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

template <typename T>
void run_one(const Options& opt) {
  sparse::CsrMatrix<T> matrix = opt.matrix == "bcsstk14"
                                    ? sparse::load_matrix_market_as<T>("data/matrices/bcsstk14.mtx")
                                    : sparse::poisson_2d<T>(opt.poisson_n);
  const auto dense_b = features<T>(matrix.ncols(), opt.width, opt.seed);
  const auto reference = sparse::cpu_spmm(matrix, dense_b, opt.width);
  std::vector<T> candidate = reference;
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);

  auto compute = [&](std::vector<T>& out) {
    if (opt.impl == "cpu") {
      out = sparse::cpu_spmm(matrix, dense_b, opt.width);
      return;
    }
#ifdef SPARSE_HAS_CUDA
    if (opt.impl == "cuda_thread") {
      sparse::cuda_spmm_host(sparse::SpmmSchedule::ThreadPerRow, matrix, dense_b, opt.width, out);
      return;
    }
    if (opt.impl == "cuda_warp") {
      sparse::cuda_spmm_host(sparse::SpmmSchedule::WarpPerRow, matrix, dense_b, opt.width, out);
      return;
    }
    if (opt.impl == "cusparse") {
      sparse::cusparse_spmm_host(matrix, dense_b, opt.width, out);
      return;
    }
#endif
    throw sparse::SparseError("unsupported --impl for this build: " + opt.impl);
  };

  compute(candidate);
  const auto report =
      sparse::compare_spmm(matrix, dense_b, opt.width, reference, candidate, atol, rtol);
  if (!report.passed) {
    throw sparse::SparseError("SpMM correctness failed: " + sparse::format_error_report(report));
  }

  for (int i = 0; i < opt.warmup; ++i) {
    compute(candidate);
  }
  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(opt.repeats));
  for (int i = 0; i < opt.repeats; ++i) {
    const double t0 = now_ms();
    compute(candidate);
    samples.push_back(now_ms() - t0);
  }
  const auto stats = sparse::summarize_timings(samples);

  const std::filesystem::path csv_path(opt.csv);
  if (csv_path.has_parent_path()) {
    std::filesystem::create_directories(csv_path.parent_path());
  }
  std::ofstream out(opt.csv, std::ios::app);
  if (!out) {
    throw sparse::SparseError("cannot write " + opt.csv);
  }
  if (out.tellp() == 0) {
    out << "implementation,precision,matrix,nrows,ncols,nnz,width,layout,seed,warmup,repeats,"
           "timing_scope,median_ms,min_ms,max_ms,stddev_ms,correctness_passed,git_commit,"
           "git_worktree,gpu,run_id\n";
  }
  std::string gpu = "cpu";
#ifdef SPARSE_HAS_CUDA
  if (sparse::cuda_device_available()) {
    gpu = sparse::cuda_device_name();
  }
#endif

  std::string kernel_event_action = "not_applicable";
  std::string resident_wall_action = "not_applicable";
  std::string per_call_wall_action = "not_applicable";
  std::string oneshot_wall_action = "not_applicable";

  auto write_row = [&](const char* scope, const sparse::TimingStats& timing) {
    out << opt.impl << ',' << sparse::precision_name<T>() << ',' << opt.matrix << ','
        << matrix.nrows() << ',' << matrix.ncols() << ',' << matrix.nnz() << ',' << opt.width
        << ",row_major," << opt.seed << ',' << opt.warmup << ',' << opt.repeats << ',' << scope
        << ',' << timing.median_ms << ',' << timing.min_ms << ',' << timing.max_ms << ','
        << timing.stddev_ms << ",1," << SPARSE_GIT_COMMIT << ',' << SPARSE_GIT_DIRTY << ','
        << gpu << ',' << opt.run_id << '\n';
    std::cout << opt.impl << ' ' << scope << " median_ms=" << timing.median_ms << '\n';
  };

#ifdef SPARSE_HAS_CUDA
  if (opt.impl != "cpu") {
    const bool use_cusparse = opt.impl == "cusparse";
    sparse::SpmmSchedule schedule = opt.impl == "cuda_warp" ? sparse::SpmmSchedule::WarpPerRow
                                                            : sparse::SpmmSchedule::ThreadPerRow;
    const auto gpu_timing = sparse::time_cuda_spmm(use_cusparse, schedule, matrix, dense_b,
                                                   opt.width, opt.warmup, opt.repeats, candidate);
    const auto gpu_report =
        sparse::compare_spmm(matrix, dense_b, opt.width, reference, candidate, atol, rtol);
    if (!gpu_report.passed) {
      throw sparse::SparseError("timed SpMM correctness failed: " +
                                sparse::format_error_report(gpu_report));
    }
    write_row("kernel_event", gpu_timing.kernel_event);
    write_row("resident_wall", gpu_timing.resident_wall);
    write_row("per_call_wall", gpu_timing.per_call_wall);
    write_row("oneshot_wall", gpu_timing.oneshot_wall);
    kernel_event_action = gpu_timing.kernel_event_action;
    resident_wall_action = gpu_timing.resident_wall_action;
    per_call_wall_action = gpu_timing.per_call_wall_action;
    oneshot_wall_action = gpu_timing.oneshot_wall_action;
    std::cout << "kernel_event_action=" << kernel_event_action << '\n';
    std::cout << "resident_wall_action=" << resident_wall_action << '\n';
    std::cout << "per_call_wall_action=" << per_call_wall_action << '\n';
    std::cout << "oneshot_wall_action=" << oneshot_wall_action << '\n';
  } else
#endif
  {
    write_row("cpu_compute", stats);
  }

  const auto stats_matrix = sparse::characterize_csr(matrix);
  const std::string fingerprint = sparse::csr_fingerprint(matrix);
  std::string matrix_file_sha256 = "synthetic";
  if (opt.matrix == "bcsstk14") {
    matrix_file_sha256 = sparse::sha256_file("data/matrices/bcsstk14.mtx");
  }
  const bool gpu_present = sparse::cuda_device_available();
  const std::string meta_path = opt.csv + "." + opt.run_id + ".meta.json";
  std::ofstream meta(meta_path);
  if (!meta) {
    throw sparse::SparseError("cannot write " + meta_path);
  }
  meta << "{\n"
       << "  \"git_commit\": \"" << SPARSE_GIT_COMMIT << "\",\n"
       << "  \"git_worktree\": \"" << SPARSE_GIT_DIRTY << "\",\n"
       << "  \"run_id\": \"" << opt.run_id << "\",\n"
       << "  \"implementation\": \"" << opt.impl << "\",\n"
       << "  \"precision\": \"" << sparse::precision_name<T>() << "\",\n"
       << "  \"matrix\": \"" << opt.matrix << "\",\n"
       << "  \"matrix_file_sha256\": \"" << matrix_file_sha256 << "\",\n"
       << "  \"csr_fingerprint\": \"" << fingerprint << "\",\n"
       << "  \"nrows\": " << stats_matrix.nrows << ",\n"
       << "  \"ncols\": " << stats_matrix.ncols << ",\n"
       << "  \"nnz\": " << stats_matrix.nnz << ",\n"
       << "  \"width\": " << opt.width << ",\n"
       << "  \"layout\": \"row_major\",\n"
       << "  \"seed\": " << opt.seed << ",\n"
       << "  \"warmup\": " << opt.warmup << ",\n"
       << "  \"repeats\": " << opt.repeats << ",\n"
       << "  \"correctness_passed\": true,\n"
       << "  \"kernel_event_action\": \"" << kernel_event_action << "\",\n"
       << "  \"resident_wall_action\": \"" << resident_wall_action << "\",\n"
       << "  \"per_call_wall_action\": \"" << per_call_wall_action << "\",\n"
       << "  \"oneshot_wall_action\": \"" << oneshot_wall_action << "\",\n"
       << "  \"cuda_compiled\": " << (sparse::cuda_compiled() ? "true" : "false") << ",\n"
       << "  \"cuda_runtime_version\": " << sparse::cuda_runtime_version() << ",\n"
       << "  \"cuda_driver_version\": " << sparse::cuda_driver_version() << ",\n"
       << "  \"gpu\": \"" << (gpu_present ? sparse::cuda_device_name() : "none") << "\",\n"
       << "  \"gpu_compute_capability\": \""
       << (gpu_present ? std::to_string(sparse::cuda_device_compute_major()) + "." +
                             std::to_string(sparse::cuda_device_compute_minor())
                       : "none")
       << "\"\n"
       << "}\n";
  std::cout << "Wrote " << opt.csv << " and " << meta_path << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    if (opt.precision == "fp32") {
      run_one<float>(opt);
    } else if (opt.precision == "fp64") {
      run_one<double>(opt);
    } else {
      throw sparse::SparseError("precision must be fp32 or fp64");
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}

#include "gpu_benchmark.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare_spmm.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/cpu_spmm_compute.hpp"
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

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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
  std::string matrix_path;
  std::vector<sparse::Index> widths = {32};
  std::string precision = "fp64";
  std::vector<std::string> impls = {"cpu"};
  int threads = 0;
  int warmup = 3;
  int repeats = 10;
  unsigned seed = 20261221u;
  std::string run_id = "local";
  std::string csv = "results/spmm/spmm_benchmark.csv";
};

const std::vector<std::string>& known_impls() {
  static const std::vector<std::string> names = {"cpu",         "cpu_openmp",  "cuda_thread",
                                                 "cuda_warp",   "cuda_tiled1", "cuda_tiled4",
                                                 "cuda_tiled8", "cusparse"};
  return names;
}

std::vector<std::string> split_list(const std::string& text, const char* name) {
  std::vector<std::string> items;
  std::istringstream input(text);
  std::string item;
  while (std::getline(input, item, ',')) {
    if (item.empty()) {
      throw sparse::SparseError(std::string(name) + " has an empty list entry");
    }
    items.push_back(item);
  }
  if (items.empty()) {
    throw sparse::SparseError(std::string(name) + " must not be empty");
  }
  return items;
}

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
      opt.matrix_path.clear();
      opt.poisson_n = parse_int(need("--poisson"), "--poisson");
    } else if (arg == "--bcsstk14") {
      opt.matrix = "bcsstk14";
      opt.matrix_path = "data/matrices/bcsstk14.mtx";
    } else if (arg == "--matrix") {
      opt.matrix_path = need("--matrix");
      opt.matrix = std::filesystem::path(opt.matrix_path).stem().string();
    } else if (arg == "--width") {
      opt.widths.clear();
      for (const std::string& item : split_list(need("--width"), "--width")) {
        opt.widths.push_back(static_cast<sparse::Index>(parse_int(item, "--width")));
      }
    } else if (arg == "--precision") {
      opt.precision = need("--precision");
    } else if (arg == "--impl") {
      opt.impls = split_list(need("--impl"), "--impl");
    } else if (arg == "--threads") {
      opt.threads = parse_int(need("--threads"), "--threads");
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
      std::cout
          << "spmm_benchmark --poisson N|--bcsstk14|--matrix PATH\n"
             "  --width W[,W...] --precision fp32|fp64|both\n"
             "  --impl NAME[,NAME...]  cpu|cpu_openmp|cuda_thread|cuda_warp|\n"
             "                         cuda_tiled1|cuda_tiled4|cuda_tiled8|cusparse\n"
             "  --threads N --warmup N --repeats N --seed S --run-id ID --csv PATH\n"
             "cpu is the extended-precision reference. Use cpu_openmp for CPU timings.\n"
             "cuda_tiledN computes N output columns per GPU thread.\n";
      std::exit(0);
    } else {
      throw sparse::SparseError("unknown argument: " + arg);
    }
  }
  if (opt.poisson_n < 1) {
    throw sparse::SparseError("--poisson must be >= 1");
  }
  for (const sparse::Index width : opt.widths) {
    if (width < 1) {
      throw sparse::SparseError("--width must be >= 1");
    }
  }
  for (const std::string& impl : opt.impls) {
    const auto& names = known_impls();
    if (std::find(names.begin(), names.end(), impl) == names.end()) {
      throw sparse::SparseError("unknown --impl: " + impl);
    }
  }
  if (opt.precision != "fp32" && opt.precision != "fp64" && opt.precision != "both") {
    throw sparse::SparseError("precision must be fp32, fp64 or both");
  }
  if (opt.threads < 0) {
    throw sparse::SparseError("--threads must be >= 0");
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

#ifdef SPARSE_HAS_CUDA
sparse::SpmmSchedule schedule_for(const std::string& impl) {
  if (impl == "cuda_warp") {
    return sparse::SpmmSchedule::WarpPerRow;
  }
  if (impl == "cuda_tiled1") {
    return sparse::SpmmSchedule::TiledColumns1;
  }
  if (impl == "cuda_tiled4") {
    return sparse::SpmmSchedule::TiledColumns4;
  }
  if (impl == "cuda_tiled8") {
    return sparse::SpmmSchedule::TiledColumns8;
  }
  return sparse::SpmmSchedule::ThreadPerRow;
}
#endif

template <typename T>
void run_one(const Options& opt, const std::string& impl, sparse::Index width,
             const sparse::CsrMatrix<T>& matrix, const std::vector<T>& dense_b,
             const std::vector<T>& reference, const std::string& fingerprint,
             const std::string& matrix_file_sha256) {
  std::vector<T> candidate;
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);
  sparse::TimingStats stats;
  const bool is_cpu = impl == "cpu" || impl == "cpu_openmp";
  if (is_cpu) {
    auto compute = [&]() {
      if (impl == "cpu") {
        candidate = sparse::cpu_spmm(matrix, dense_b, width);
      } else {
        sparse::cpu_spmm_compute(matrix, dense_b, width, candidate);
      }
    };
    for (int i = 0; i < opt.warmup; ++i) {
      compute();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(opt.repeats));
    for (int i = 0; i < opt.repeats; ++i) {
      const double t0 = now_ms();
      compute();
      samples.push_back(now_ms() - t0);
    }
    const auto report =
        sparse::compare_spmm(matrix, dense_b, width, reference, candidate, atol, rtol);
    if (!report.passed) {
      throw sparse::SparseError("SpMM correctness failed: " + sparse::format_error_report(report));
    }
    stats = sparse::summarize_timings(samples);
  }
#ifndef SPARSE_HAS_CUDA
  if (!is_cpu) {
    throw sparse::SparseError("unsupported --impl for this build: " + impl);
  }
#endif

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
    out << impl << ',' << sparse::precision_name<T>() << ',' << opt.matrix << ','
        << matrix.nrows() << ',' << matrix.ncols() << ',' << matrix.nnz() << ',' << width
        << ",row_major," << opt.seed << ',' << opt.warmup << ',' << opt.repeats << ',' << scope
        << ',' << timing.median_ms << ',' << timing.min_ms << ',' << timing.max_ms << ','
        << timing.stddev_ms << ",1," << SPARSE_GIT_COMMIT << ',' << SPARSE_GIT_DIRTY << ','
        << gpu << ',' << opt.run_id << '\n';
    std::cout << impl << ' ' << scope << " median_ms=" << timing.median_ms << '\n';
  };

#ifdef SPARSE_HAS_CUDA
  if (!is_cpu) {
    const bool use_cusparse = impl == "cusparse";
    const sparse::SpmmSchedule schedule = schedule_for(impl);
    const auto gpu_timing = sparse::time_cuda_spmm(use_cusparse, schedule, matrix, dense_b,
                                                   width, opt.warmup, opt.repeats, candidate);
    const auto gpu_report =
        sparse::compare_spmm(matrix, dense_b, width, reference, candidate, atol, rtol);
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
  const bool gpu_present = sparse::cuda_device_available();
  // One combination writes a .meta.json file. A list appends one JSON object per
  // line to a .meta.jsonl file.
  const bool single = opt.impls.size() == 1 && opt.widths.size() == 1 && opt.precision != "both";
  const std::string meta_path =
      opt.csv + "." + opt.run_id + (single ? ".meta.json" : ".meta.jsonl");
  std::ofstream meta_file(meta_path, single ? std::ios::trunc : std::ios::app);
  if (!meta_file) {
    throw sparse::SparseError("cannot write " + meta_path);
  }
  std::ostringstream meta;
  meta << "{\n"
       << "  \"git_commit\": \"" << SPARSE_GIT_COMMIT << "\",\n"
       << "  \"git_worktree\": \"" << SPARSE_GIT_DIRTY << "\",\n"
       << "  \"run_id\": \"" << opt.run_id << "\",\n"
       << "  \"implementation\": \"" << impl << "\",\n"
       << "  \"precision\": \"" << sparse::precision_name<T>() << "\",\n"
       << "  \"matrix\": \"" << opt.matrix << "\",\n"
       << "  \"matrix_file_sha256\": \"" << matrix_file_sha256 << "\",\n"
       << "  \"csr_fingerprint\": \"" << fingerprint << "\",\n"
       << "  \"nrows\": " << stats_matrix.nrows << ",\n"
       << "  \"ncols\": " << stats_matrix.ncols << ",\n"
       << "  \"nnz\": " << stats_matrix.nnz << ",\n"
       << "  \"mean_nnz_per_row\": " << stats_matrix.mean_nnz_per_row << ",\n"
       << "  \"median_nnz_per_row\": " << stats_matrix.median_nnz_per_row << ",\n"
       << "  \"min_nnz_per_row\": " << stats_matrix.min_nnz_per_row << ",\n"
       << "  \"max_nnz_per_row\": " << stats_matrix.max_nnz_per_row << ",\n"
       << "  \"stddev_nnz_per_row\": " << stats_matrix.stddev_nnz_per_row << ",\n"
       << "  \"cpu\": \"" << sparse::host_cpu_name() << "\",\n"
       << "  \"cpu_threads\": "
       << (impl == "cpu_openmp" ? sparse::openmp_max_threads() : 1) << ",\n"
       << "  \"width\": " << width << ",\n"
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
  std::string meta_text = meta.str();
  if (!single) {
    std::replace(meta_text.begin(), meta_text.end() - 1, '\n', ' ');
  }
  meta_file << meta_text;
  std::cout << "Wrote " << opt.csv << " and " << meta_path << '\n';
}

// B, the reference result and the fingerprint are shared by every implementation.
template <typename T>
void run_precision(const Options& opt, const sparse::CsrMatrix<double>& source,
                   const std::string& matrix_file_sha256) {
  const sparse::CsrMatrix<T> matrix = source.cast<T>();
  matrix.validate();
  const std::string fingerprint = sparse::csr_fingerprint(matrix);
  for (const sparse::Index width : opt.widths) {
    const auto dense_b = features<T>(matrix.ncols(), width, opt.seed);
    const auto reference = sparse::cpu_spmm(matrix, dense_b, width);
    for (const std::string& impl : opt.impls) {
      run_one<T>(opt, impl, width, matrix, dense_b, reference, fingerprint, matrix_file_sha256);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    if (opt.threads > 0) {
      sparse::set_cpu_thread_count(opt.threads);
    }
    const auto source = opt.matrix_path.empty() ? sparse::poisson_2d<double>(opt.poisson_n)
                                                : sparse::load_matrix_market(opt.matrix_path);
    const std::string file_sha256 =
        opt.matrix_path.empty() ? "synthetic" : sparse::sha256_file(opt.matrix_path);
    if (opt.precision != "fp64") {
      run_precision<float>(opt, source, file_sha256);
    }
    if (opt.precision != "fp32") {
      run_precision<double>(opt, source, file_sha256);
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}

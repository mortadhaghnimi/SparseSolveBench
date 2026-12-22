#include "gpu_benchmark.hpp"

#include "sparse/backend.hpp"
#include "sparse/cpu_compute.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"
#include "sparse/matrix_stats.hpp"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef SPARSE_MATRIX_DIR
#define SPARSE_MATRIX_DIR "data/matrices"
#endif
#ifndef SPARSE_GIT_COMMIT
#define SPARSE_GIT_COMMIT "unknown"
#endif
#ifndef SPARSE_GIT_DIRTY
#define SPARSE_GIT_DIRTY "unknown"
#endif
#ifndef SPARSE_BUILD_TYPE
#define SPARSE_BUILD_TYPE "unspecified"
#endif

namespace {

struct Options {
  std::string matrix_path;
  std::string matrix_name = "poisson2d_n64";
  int poisson_n = 64;
  int random_rows = 0;
  int random_cols = 0;
  int random_max_nnz = 16;
  unsigned seed = 20261221u;
  std::string precision = "both";
  std::string impl = "all";
  int warmup = 5;
  int repeats = 25;
  int threads = 0;
  std::string csv_path = "results/spmv/spmv_benchmark.csv";
};

std::string compiler_id() {
#if defined(__clang__)
  return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("gcc ") + __VERSION__;
#elif defined(_MSC_VER)
  return std::string("msvc ") + std::to_string(_MSC_VER);
#else
  return "unknown";
#endif
}

std::string utc_timestamp() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
#ifdef _WIN32
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  std::ostringstream out;
  out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
  return out.str();
}

void print_help() {
  std::cout
      << "Usage: spmv_benchmark [options]\n"
      << "  --matrix PATH          Matrix Market file\n"
      << "  --bcsstk14             Use data/matrices/bcsstk14.mtx\n"
      << "  --poisson N            Synthetic 2D Poisson grid (default 64)\n"
      << "  --random ROWS COLS     Deterministic irregular random matrix\n"
      << "  --random-max-nnz K     Max nonzeros per random row (default 16)\n"
      << "  --seed S               RNG seed (default 20261221)\n"
      << "  --precision fp32|fp64|both\n"
      << "  --impl all|cpu|cpu_reference|cpu_serial_compute|cpu_openmp_compute|\n"
      << "         cuda_thread_per_row|cuda_warp_per_row|cuda_short_rows|\n"
      << "         cuda_adaptive|cuda_generated_lpr8|cuda_generated_lpr16|cusparse\n"
      << "  --threads N            OpenMP threads for cpu_openmp_compute\n"
      << "  --warmup N             Warm-up iterations (default 5)\n"
      << "  --repeats N            Timed repeats (default 25)\n"
      << "  --csv PATH             Machine-readable output CSV\n"
      << "\n"
      << "cpu_reference validates CSR on every call and accumulates in higher precision.\n"
      << "cpu_serial_compute and cpu_openmp_compute validate once, reuse output storage,\n"
      << "and accumulate in the working precision. GPU speedups should use a compute-only\n"
      << "CPU path as the denominator. Historical CSVs used the name cpu.\n";
}

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw sparse::SparseError(std::string("missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      print_help();
      std::exit(0);
    } else if (arg == "--matrix") {
      opt.matrix_path = need("--matrix");
      opt.matrix_name = opt.matrix_path;
      opt.poisson_n = 0;
    } else if (arg == "--bcsstk14") {
      opt.matrix_path = std::string(SPARSE_MATRIX_DIR) + "/bcsstk14.mtx";
      opt.matrix_name = "bcsstk14";
      opt.poisson_n = 0;
    } else if (arg == "--poisson") {
      opt.poisson_n = std::stoi(need("--poisson"));
      opt.matrix_name = "poisson2d_n" + std::to_string(opt.poisson_n);
      opt.random_rows = 0;
    } else if (arg == "--random") {
      opt.random_rows = std::stoi(need("--random"));
      opt.random_cols = std::stoi(need("--random"));
      opt.poisson_n = 0;
      opt.matrix_name = "random_" + std::to_string(opt.random_rows) + "x" +
                        std::to_string(opt.random_cols);
    } else if (arg == "--random-max-nnz") {
      opt.random_max_nnz = std::stoi(need("--random-max-nnz"));
    } else if (arg == "--seed") {
      opt.seed = static_cast<unsigned>(std::stoul(need("--seed")));
    } else if (arg == "--precision") {
      opt.precision = need("--precision");
    } else if (arg == "--impl") {
      opt.impl = need("--impl");
    } else if (arg == "--threads") {
      opt.threads = std::stoi(need("--threads"));
    } else if (arg == "--warmup") {
      opt.warmup = std::stoi(need("--warmup"));
    } else if (arg == "--repeats") {
      opt.repeats = std::stoi(need("--repeats"));
    } else if (arg == "--csv") {
      opt.csv_path = need("--csv");
    } else {
      throw sparse::SparseError("unknown argument: " + arg);
    }
  }
  return opt;
}

struct ImplSelection {
  bool cpu_reference = false;
  bool cpu_serial = false;
  bool cpu_openmp = false;
  std::vector<sparse::Backend> gpu;
};

ImplSelection selected_impls(const Options& opt) {
  ImplSelection sel;
  if (opt.impl == "all") {
    sel.cpu_reference = true;
    sel.cpu_serial = true;
    sel.cpu_openmp = sparse::openmp_compiled();
    if (sparse::cuda_compiled() && sparse::cuda_device_available()) {
      sel.gpu = {sparse::Backend::CudaThreadPerRow, sparse::Backend::CudaWarpPerRow,
                 sparse::Backend::CudaShortRows,    sparse::Backend::CudaAdaptive,
                 sparse::Backend::CudaGeneratedLpr8, sparse::Backend::CudaGeneratedLpr16,
                 sparse::Backend::Cusparse};
    }
    return sel;
  }
  sparse::CpuComputeKind cpu_kind;
  if (sparse::cpu_compute_from_string(opt.impl, &cpu_kind)) {
    sel.cpu_reference = cpu_kind == sparse::CpuComputeKind::Reference;
    sel.cpu_serial = cpu_kind == sparse::CpuComputeKind::Serial;
    sel.cpu_openmp = cpu_kind == sparse::CpuComputeKind::OpenMP;
    return sel;
  }
  sparse::Backend backend;
  if (!sparse::backend_from_string(opt.impl, &backend) || backend == sparse::Backend::Cpu) {
    throw sparse::SparseError("unknown implementation: " + opt.impl);
  }
  sel.gpu.push_back(backend);
  return sel;
}

void write_csv_header(std::ofstream& out) {
  out << "device,implementation,precision,matrix,nrows,ncols,nnz,warmup,repeats,"
         "correctness_passed,max_abs_error,max_rel_error,"
         "kernel_event_median_ms,kernel_event_stddev_ms,kernel_event_min_ms,kernel_event_max_ms,"
         "resident_wall_median_ms,resident_wall_stddev_ms,resident_wall_min_ms,resident_wall_max_ms,"
         "per_call_wall_median_ms,per_call_wall_stddev_ms,per_call_wall_min_ms,per_call_wall_max_ms,"
         "oneshot_wall_median_ms,oneshot_wall_stddev_ms,oneshot_wall_min_ms,oneshot_wall_max_ms,"
         "h2d_event_median_ms,h2d_event_stddev_ms,d2h_event_median_ms,d2h_event_stddev_ms\n";
}

std::string csv_escape(const std::string& text) {
  if (text.find_first_of(",\"\n") == std::string::npos) {
    return text;
  }
  std::string escaped = "\"";
  for (char ch : text) {
    if (ch == '"') {
      escaped += "\"\"";
    } else {
      escaped += ch;
    }
  }
  escaped += '"';
  return escaped;
}

void write_stats(std::ofstream& out, const sparse::TimingStats& stats) {
  out << stats.median_ms << ',' << stats.stddev_ms << ',' << stats.min_ms << ','
      << stats.max_ms;
}

void write_csv_row(std::ofstream& out, const sparse::BenchmarkRecord& rec) {
  out << csv_escape(rec.device) << ',' << rec.implementation << ',' << rec.precision << ','
      << csv_escape(rec.matrix_name) << ',' << rec.nrows << ',' << rec.ncols << ',' << rec.nnz
      << ',' << rec.warmup << ',' << rec.repeats << ','
      << (rec.correctness.passed ? 1 : 0) << ',' << rec.correctness.max_abs_error << ','
      << rec.correctness.max_rel_error << ',';
  write_stats(out, rec.kernel_event);
  out << ',';
  write_stats(out, rec.resident_wall);
  out << ',';
  write_stats(out, rec.per_call_wall);
  out << ',';
  write_stats(out, rec.oneshot_wall);
  out << ',' << rec.h2d_event.median_ms << ',' << rec.h2d_event.stddev_ms << ','
      << rec.d2h_event.median_ms << ',' << rec.d2h_event.stddev_ms << '\n';
}

std::string json_escape(const std::string& text) {
  std::string escaped;
  escaped.reserve(text.size());
  for (char ch : text) {
    switch (ch) {
      case '\\':
        escaped += "\\\\";
        break;
      case '"':
        escaped += "\\\"";
        break;
      case '\n':
        escaped += "\\n";
        break;
      default:
        escaped += ch;
        break;
    }
  }
  return escaped;
}

void write_timing_json(std::ofstream& out, const char* name, const sparse::TimingStats& stats,
                       bool trailing_comma) {
  out << "      \"" << name << "\": {"
      << "\"median_ms\": " << stats.median_ms << ", "
      << "\"min_ms\": " << stats.min_ms << ", "
      << "\"max_ms\": " << stats.max_ms << ", "
      << "\"mean_ms\": " << stats.mean_ms << ", "
      << "\"stddev_ms\": " << stats.stddev_ms << ", "
      << "\"p25_ms\": " << stats.p25_ms << ", "
      << "\"p75_ms\": " << stats.p75_ms << ", "
      << "\"samples\": " << stats.samples << "}"
      << (trailing_comma ? "," : "") << "\n";
}

void write_sidecar(const std::string& csv_path, const Options& opt,
                   const sparse::MatrixStats& stats, int threads_used,
                   const std::vector<sparse::BenchmarkRecord>& records) {
  const std::string meta_path = csv_path + ".meta.json";
  std::ofstream out(meta_path);
  if (!out) {
    throw sparse::SparseError("failed to open metadata sidecar: " + meta_path);
  }
  const bool gpu_present = sparse::cuda_device_available();
  out << "{\n"
      << "  \"timestamp_utc\": \"" << utc_timestamp() << "\",\n"
      << "  \"git_commit\": \"" << SPARSE_GIT_COMMIT << "\",\n"
      << "  \"git_worktree\": \"" << SPARSE_GIT_DIRTY << "\",\n"
      << "  \"compiler\": \"" << json_escape(compiler_id()) << "\",\n"
      << "  \"build_type\": \"" << SPARSE_BUILD_TYPE << "\",\n"
      << "  \"cpu\": \"" << json_escape(sparse::host_cpu_name()) << "\",\n"
      << "  \"openmp_compiled\": " << (sparse::openmp_compiled() ? "true" : "false") << ",\n"
      << "  \"cpu_threads\": " << threads_used << ",\n"
      << "  \"cuda_compiled\": " << (sparse::cuda_compiled() ? "true" : "false") << ",\n"
      << "  \"cuda_runtime_version\": " << sparse::cuda_runtime_version() << ",\n"
      << "  \"cuda_driver_version\": " << sparse::cuda_driver_version() << ",\n"
      << "  \"gpu\": \"" << json_escape(gpu_present ? sparse::cuda_device_name() : "none")
      << "\",\n"
      << "  \"gpu_compute_capability\": \""
      << (gpu_present ? std::to_string(sparse::cuda_device_compute_major()) + "." +
                            std::to_string(sparse::cuda_device_compute_minor())
                      : "none")
      << "\",\n"
      << "  \"precision_request\": \"" << opt.precision << "\",\n"
      << "  \"implementation_request\": \"" << opt.impl << "\",\n"
      << "  \"warmup\": " << opt.warmup << ",\n"
      << "  \"repeats\": " << opt.repeats << ",\n"
      << "  \"oneshot_warmup\": " << (opt.warmup > 0 ? 1 : 0) << ",\n"
      << "  \"seed\": " << opt.seed << ",\n"
      << "  \"matrix\": \"" << json_escape(opt.matrix_name) << "\",\n"
      << "  \"nrows\": " << stats.nrows << ",\n"
      << "  \"ncols\": " << stats.ncols << ",\n"
      << "  \"nnz\": " << stats.nnz << ",\n"
      << "  \"mean_nnz_per_row\": " << stats.mean_nnz_per_row << ",\n"
      << "  \"median_nnz_per_row\": " << stats.median_nnz_per_row << ",\n"
      << "  \"p25_nnz_per_row\": " << stats.p25_nnz_per_row << ",\n"
      << "  \"p75_nnz_per_row\": " << stats.p75_nnz_per_row << ",\n"
      << "  \"min_nnz_per_row\": " << stats.min_nnz_per_row << ",\n"
      << "  \"max_nnz_per_row\": " << stats.max_nnz_per_row << ",\n"
      << "  \"stddev_nnz_per_row\": " << stats.stddev_nnz_per_row << ",\n"
      << "  \"empty_row_fraction\": " << stats.empty_row_fraction << ",\n"
      << "  \"rows_len_1_to_8\": " << stats.rows_len_1_to_8 << ",\n"
      << "  \"rows_len_9_to_32\": " << stats.rows_len_9_to_32 << ",\n"
      << "  \"rows_len_gt_32\": " << stats.rows_len_gt_32 << ",\n"
      << "  \"csv_schema\": \"historical-compatible; extra statistics live in this sidecar\",\n"
      << "  \"records\": [\n";
  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto& rec = records[i];
    out << "    {\n"
        << "      \"implementation\": \"" << json_escape(rec.implementation) << "\",\n"
        << "      \"precision\": \"" << rec.precision << "\",\n"
        << "      \"device\": \"" << json_escape(rec.device) << "\",\n"
        << "      \"correctness_passed\": " << (rec.correctness.passed ? "true" : "false")
        << ",\n"
        << "      \"max_abs_error\": " << rec.correctness.max_abs_error << ",\n"
        << "      \"max_rel_error\": " << rec.correctness.max_rel_error << ",\n";
    write_timing_json(out, "kernel_event", rec.kernel_event, true);
    write_timing_json(out, "resident_wall", rec.resident_wall, true);
    write_timing_json(out, "per_call_wall", rec.per_call_wall, true);
    write_timing_json(out, "oneshot_wall", rec.oneshot_wall, false);
    out << "    }" << (i + 1 == records.size() ? "\n" : ",\n");
  }
  out << "  ]\n}\n";
}

void print_record(const sparse::BenchmarkRecord& rec) {
  std::cout << std::left << std::setw(28) << rec.implementation << std::setw(8)
            << rec.precision << " nrows=" << rec.nrows << " ncols=" << rec.ncols
            << " nnz=" << rec.nnz << " device=\"" << rec.device << "\""
            << " correctness=" << (rec.correctness.passed ? "pass" : "fail")
            << " max_abs=" << rec.correctness.max_abs_error
            << " kernel_event_median_ms=" << rec.kernel_event.median_ms
            << " resident_wall_median_ms=" << rec.resident_wall.median_ms
            << " per_call_wall_median_ms=" << rec.per_call_wall.median_ms
            << " oneshot_wall_median_ms=" << rec.oneshot_wall.median_ms << "\n";
}

template <typename T>
sparse::CsrMatrix<T> build_matrix(const Options& opt) {
  if (!opt.matrix_path.empty()) {
    return sparse::load_matrix_market_as<T>(opt.matrix_path);
  }
  if (opt.random_rows > 0) {
    return sparse::random_csr<T>(opt.random_rows, opt.random_cols, 0, opt.random_max_nnz,
                                 opt.seed);
  }
  return sparse::poisson_2d<T>(opt.poisson_n);
}

template <typename T>
sparse::MatrixStats run_precision(const Options& opt, const ImplSelection& sel,
                                  std::ofstream& csv, int threads,
                                  std::vector<sparse::BenchmarkRecord>* records) {
  const auto matrix = build_matrix<T>(opt);
  const auto stats = sparse::characterize_csr(matrix);
  const auto x = sparse::deterministic_vector<T>(matrix.ncols(), opt.seed + 1u);
  std::cout << "Matrix " << opt.matrix_name << " precision=" << sparse::precision_name<T>()
            << " nrows=" << matrix.nrows() << " ncols=" << matrix.ncols()
            << " nnz=" << matrix.nnz() << " mean_nnz_per_row=" << stats.mean_nnz_per_row
            << " max_nnz_per_row=" << stats.max_nnz_per_row << "\n";

  auto emit = [&](const sparse::BenchmarkRecord& rec) {
    if (!rec.correctness.passed) {
      throw sparse::SparseError("refusing to record a failed correctness check for " +
                                rec.implementation);
    }
    print_record(rec);
    write_csv_row(csv, rec);
    records->push_back(rec);
  };

  if (sel.cpu_reference) {
    emit(sparse::benchmark_cpu_compute(matrix, x, opt.matrix_name, opt.warmup, opt.repeats,
                                      sparse::CpuComputeKind::Reference, 1));
  }
  if (sel.cpu_serial) {
    emit(sparse::benchmark_cpu_compute(matrix, x, opt.matrix_name, opt.warmup, opt.repeats,
                                      sparse::CpuComputeKind::Serial, 1));
  }
  if (sel.cpu_openmp) {
    emit(sparse::benchmark_cpu_compute(matrix, x, opt.matrix_name, opt.warmup, opt.repeats,
                                      sparse::CpuComputeKind::OpenMP, threads));
  }
  for (sparse::Backend backend : sel.gpu) {
#ifdef SPARSE_HAS_CUDA
    if (!sparse::cuda_device_available()) {
      throw sparse::SparseError(
          "GPU implementation requested but no CUDA device is available");
    }
    emit(sparse::benchmark_gpu_spmv(backend, matrix, x, opt.matrix_name, opt.warmup,
                                    opt.repeats));
#else
    throw sparse::SparseError(std::string("implementation ") + sparse::backend_name(backend) +
                              " requires a CUDA-enabled build");
#endif
  }
  return stats;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse_args(argc, argv);
    if (opt.precision != "fp32" && opt.precision != "fp64" && opt.precision != "both") {
      throw sparse::SparseError("precision must be fp32, fp64 or both");
    }

    int threads = opt.threads;
    if (threads <= 0) {
      threads = sparse::openmp_max_threads();
    }
    if (const char* slurm_cpus = std::getenv("SLURM_CPUS_PER_TASK")) {
      const int slurm_threads = std::atoi(slurm_cpus);
      if (slurm_threads > 0 && threads > slurm_threads) {
        threads = slurm_threads;
      }
    }

    if (!sparse::cuda_compiled()) {
      std::cout << "CUDA support: not compiled (CPU-only build)\n";
    } else if (!sparse::cuda_device_available()) {
      std::cout << "CUDA support: compiled, but no CUDA device is available. "
                   "GPU implementations will be skipped unless explicitly requested.\n";
    } else {
      std::cout << "CUDA device: " << sparse::cuda_device_name() << "\n";
    }
    std::cout << "OpenMP: " << (sparse::openmp_compiled() ? "enabled" : "not compiled")
              << " threads=" << threads << "\n";

    const auto sel = selected_impls(opt);
    if (sel.cpu_openmp && !sparse::openmp_compiled()) {
      throw sparse::SparseError("cpu_openmp_compute requires an OpenMP-enabled build");
    }
    for (sparse::Backend backend : sel.gpu) {
      if (!sparse::backend_available(backend)) {
        throw sparse::SparseError(std::string("requested backend unavailable: ") +
                                  sparse::backend_name(backend));
      }
    }

    const std::filesystem::path csv_path(opt.csv_path);
    if (csv_path.has_parent_path()) {
      std::filesystem::create_directories(csv_path.parent_path());
    }
    std::ofstream csv(opt.csv_path);
    if (!csv) {
      throw sparse::SparseError("failed to open CSV output: " + opt.csv_path);
    }
    write_csv_header(csv);

    std::cout << "Timing labels:\n"
              << "  kernel_event : CUDA events around SpMV only; matrix and vectors resident\n"
              << "  resident_wall: host clock around repeated resident SpMV, including sync\n"
              << "  per_call_wall: host clock around H2D(x) + SpMV + D2H(y); matrix resident\n"
              << "  oneshot_wall : host clock around upload + optional cuSPARSE setup + per-call work\n"
              << "  CPU rows repeat the host compute time in every timing column\n";

    sparse::MatrixStats stats;
    std::vector<sparse::BenchmarkRecord> records;
    if (opt.precision == "fp32" || opt.precision == "both") {
      stats = run_precision<float>(opt, sel, csv, threads, &records);
    }
    if (opt.precision == "fp64" || opt.precision == "both") {
      stats = run_precision<double>(opt, sel, csv, threads, &records);
    }
    write_sidecar(opt.csv_path, opt, stats, threads, records);
    std::cout << "Wrote " << opt.csv_path << " and " << opt.csv_path << ".meta.json\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}

#include "gpu_benchmark.hpp"

#include "sparse/backend.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/generators.hpp"
#include "sparse/matrix_market.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef SPARSE_MATRIX_DIR
#define SPARSE_MATRIX_DIR "data/matrices"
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
  std::string csv_path = "results/spmv/spmv_benchmark.csv";
};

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
      << "  --impl all|cpu|cuda_thread_per_row|cuda_warp_per_row|cusparse\n"
      << "  --warmup N             Warm-up iterations (default 5)\n"
      << "  --repeats N            Timed repeats (default 25)\n"
      << "  --csv PATH             Machine-readable output CSV\n"
      << "\n"
      << "Every backend is checked against the serial CPU reference before timing.\n"
      << "CPU time is a host clock around cpu_spmv, including CSR validation.\n"
      << "FP32 CPU accumulation uses double; FP64 uses long double.\n"
      << "max_rel_error is max |cand-ref| / sum_k |A_ik x_k| over rows.\n"
      << "GPU kernel time uses CUDA events. Host wall-clock times cover:\n"
      << "  resident_wall  repeated SpMV with matrix and vectors resident\n"
      << "  per_call_wall  H2D(x) + SpMV + D2H(y), matrix resident\n"
      << "  oneshot_wall   matrix upload + optional cuSPARSE setup + per-call work\n";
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

std::vector<sparse::Backend> selected_backends(const Options& opt) {
  std::vector<sparse::Backend> backends;
  if (opt.impl == "all") {
    backends.push_back(sparse::Backend::Cpu);
    if (sparse::cuda_compiled() && sparse::cuda_device_available()) {
      backends.push_back(sparse::Backend::CudaThreadPerRow);
      backends.push_back(sparse::Backend::CudaWarpPerRow);
      backends.push_back(sparse::Backend::Cusparse);
    }
    return backends;
  }
  sparse::Backend backend;
  if (!sparse::backend_from_string(opt.impl, &backend)) {
    throw sparse::SparseError("unknown implementation: " + opt.impl);
  }
  backends.push_back(backend);
  return backends;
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

void print_record(const sparse::BenchmarkRecord& rec) {
  std::cout << std::left << std::setw(22) << rec.implementation << std::setw(8)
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
void run_precision(const Options& opt, const std::vector<sparse::Backend>& backends,
                   std::ofstream& csv) {
  const auto matrix = build_matrix<T>(opt);
  const auto x = sparse::deterministic_vector<T>(matrix.ncols(), opt.seed + 1u);
  std::cout << "Matrix " << opt.matrix_name << " precision=" << sparse::precision_name<T>()
            << " nrows=" << matrix.nrows() << " ncols=" << matrix.ncols()
            << " nnz=" << matrix.nnz() << "\n";

  for (sparse::Backend backend : backends) {
    sparse::BenchmarkRecord rec;
    if (backend == sparse::Backend::Cpu) {
      rec = sparse::benchmark_cpu_spmv(matrix, x, opt.matrix_name, opt.warmup, opt.repeats);
    } else {
#ifdef SPARSE_HAS_CUDA
      if (!sparse::cuda_device_available()) {
        throw sparse::SparseError(
            "GPU implementation requested but no CUDA device is available");
      }
      rec = sparse::benchmark_gpu_spmv(backend, matrix, x, opt.matrix_name, opt.warmup,
                                       opt.repeats);
#else
      throw sparse::SparseError(std::string("implementation ") +
                                sparse::backend_name(backend) +
                                " requires a CUDA-enabled build");
#endif
    }
    print_record(rec);
    write_csv_row(csv, rec);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse_args(argc, argv);
    if (opt.precision != "fp32" && opt.precision != "fp64" && opt.precision != "both") {
      throw sparse::SparseError("precision must be fp32, fp64 or both");
    }

    if (!sparse::cuda_compiled()) {
      std::cout << "CUDA support: not compiled (CPU-only build)\n";
    } else if (!sparse::cuda_device_available()) {
      std::cout << "CUDA support: compiled, but no CUDA device is available. "
                   "GPU implementations will be skipped unless explicitly requested.\n";
    } else {
      std::cout << "CUDA device: " << sparse::cuda_device_name() << "\n";
    }

    const auto backends = selected_backends(opt);
    for (sparse::Backend backend : backends) {
      if (!sparse::backend_available(backend) && backend != sparse::Backend::Cpu) {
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
              << "  oneshot_wall : host clock around upload + optional cuSPARSE setup + per-call work\n";

    if (opt.precision == "fp32" || opt.precision == "both") {
      run_precision<float>(opt, backends, csv);
    }
    if (opt.precision == "fp64" || opt.precision == "both") {
      run_precision<double>(opt, backends, csv);
    }
    std::cout << "Wrote " << opt.csv_path << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}

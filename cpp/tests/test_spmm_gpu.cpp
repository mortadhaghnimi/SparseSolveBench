#include "check.hpp"
#include "sparse/backend.hpp"
#include "sparse/compare.hpp"
#include "sparse/compare_spmm.hpp"
#include "sparse/cpu_spmm.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/csr_matrix.hpp"
#include "sparse/exception.hpp"
#include "sparse/generators.hpp"

#ifdef SPARSE_HAS_CUDA
#include "sparse/cuda_dsl_spmv.hpp"
#include "sparse/cuda_spmm.hpp"
#include "sparse/cuda_spmv.hpp"
#include <cuda_runtime.h>
#endif

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using sparse::Index;
constexpr int kSkipReturnCode = 77;

enum class BackendGroup { All, Custom, Cusparse };

BackendGroup g_backend_group = BackendGroup::All;

const char* backend_group_name(BackendGroup group) {
  switch (group) {
    case BackendGroup::All:
      return "all";
    case BackendGroup::Custom:
      return "custom";
    case BackendGroup::Cusparse:
      return "cusparse";
  }
  return "unknown";
}

bool include_custom_backends() {
  return g_backend_group == BackendGroup::All || g_backend_group == BackendGroup::Custom;
}

bool include_cusparse_backend() {
  return g_backend_group == BackendGroup::All || g_backend_group == BackendGroup::Cusparse;
}

void print_help() {
  std::cout
      << "Usage: sparse_spmm_gpu_tests [--backends all|custom|cusparse]\n"
      << "  default / --backends all       Run custom GPU kernels and cuSPARSE\n"
      << "  --backends custom              Run custom GPU kernels only\n"
      << "  --backends cusparse            Run cuSPARSE only\n";
}

BackendGroup parse_args(int argc, char** argv) {
  BackendGroup group = BackendGroup::All;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_help();
      std::exit(0);
    }
    if (arg == "--backends") {
      if (i + 1 >= argc) {
        throw sparse::SparseError("missing value for --backends");
      }
      const std::string value = argv[++i];
      if (value == "all") {
        group = BackendGroup::All;
      } else if (value == "custom") {
        group = BackendGroup::Custom;
      } else if (value == "cusparse") {
        group = BackendGroup::Cusparse;
      } else {
        throw sparse::SparseError("backends must be all, custom or cusparse");
      }
      continue;
    }
    throw sparse::SparseError("unknown argument: " + arg);
  }
  return group;
}

template <typename T>
std::vector<T> dense_features(Index ncols, Index width, unsigned seed) {
  std::vector<T> values(static_cast<std::size_t>(ncols) * static_cast<std::size_t>(width));
  unsigned state = seed;
  for (std::size_t i = 0; i < values.size(); ++i) {
    state = state * 1664525u + 1013904223u;
    values[i] = static_cast<T>((state % 1000u) / 1000.0);
  }
  return values;
}

#ifdef SPARSE_HAS_CUDA
template <typename T>
void check_spmv_case(const sparse::CsrMatrix<T>& matrix, const std::vector<T>& x,
                     const char* name, T atol, T rtol) {
  const auto y_cpu = sparse::cpu_spmv(matrix, x);
  std::vector<T> y_cusparse;
  if (include_cusparse_backend()) {
    sparse::cuda_spmv_host(sparse::Backend::Cusparse, matrix, x, y_cusparse);
    const auto cusparse_report =
        sparse::compare_spmv(matrix, x, y_cpu, y_cusparse, atol, rtol);
    CHECK_MSG(cusparse_report.passed, std::string(name) + " cuSPARSE " +
                                          sparse::format_error_report(cusparse_report));
  }

  if (!include_custom_backends()) {
    return;
  }
  for (sparse::DslSpmvSchedule schedule :
       {sparse::DslSpmvSchedule::Thread, sparse::DslSpmvSchedule::Lpr8,
        sparse::DslSpmvSchedule::Lpr16, sparse::DslSpmvSchedule::Warp}) {
    std::vector<T> y_dsl;
    sparse::cuda_dsl_spmv_host(schedule, matrix, x, y_dsl);
    const auto cpu_report = sparse::compare_spmv(matrix, x, y_cpu, y_dsl, atol, rtol);
    CHECK_MSG(cpu_report.passed, std::string(name) + " " +
                                     sparse::dsl_schedule_name(schedule) + " vs CPU " +
                                     sparse::format_error_report(cpu_report));
    if (include_cusparse_backend()) {
      const auto vendor_report =
          sparse::compare_spmv(matrix, x, y_cusparse, y_dsl, atol, rtol);
      CHECK_MSG(vendor_report.passed, std::string(name) + " " +
                                          sparse::dsl_schedule_name(schedule) +
                                          " vs cuSPARSE " +
                                          sparse::format_error_report(vendor_report));
    }
  }
}

template <typename T>
void check_gpu_spmm_and_dsl() {
  sparse_test::begin(std::string("gpu_spmm_and_dsl_") + sparse::precision_name<T>() + "_" +
                     backend_group_name(g_backend_group));
  T atol = T(0);
  T rtol = T(0);
  sparse::default_spmv_tolerances(&atol, &rtol);

  const auto matrix = sparse::random_csr<T>(32, 24, 0, 9, 123u);
  const auto x = sparse::deterministic_vector<T>(matrix.ncols(), 5u);
  check_spmv_case(matrix, x, "random", atol, rtol);

  if (include_custom_backends()) {
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);
    std::vector<T> y_stream;
    sparse::cuda_dsl_spmv_host(sparse::DslSpmvSchedule::Warp, matrix, x, y_stream, stream);
    CHECK(sparse::compare_spmv(matrix, x, sparse::cpu_spmv(matrix, x), y_stream, atol, rtol)
              .passed);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  }

  sparse::CsrMatrix<T> rect(3, 5, {0, 2, 2, 5}, {0, 4, 1, 2, 3}, {T(1), T(2), T(3), T(4), T(5)});
  sparse::CsrMatrix<T> zero(2, 2, {0, 0, 0}, {}, {});
  sparse::CsrMatrix<T> zero_rows(0, 3, {0}, {}, {});
  sparse::CsrMatrix<T> empty_rows(3, 2, {0, 1, 1, 2}, {0, 1}, {T(2), T(3)});
  sparse::CsrMatrix<T> dup(2, 3, {0, 2, 3}, {1, 1, 0}, {T(1), T(4), T(2)});
  const auto long_rows = sparse::long_row_csr<T>(4, 40, 32, 8u);
  const auto skewed = sparse::skewed_csr<T>(12, 18, 2, 14, 3, 4u);

  check_spmv_case(rect, sparse::deterministic_vector<T>(rect.ncols(), 11u), "rectangular",
                  atol, rtol);
  check_spmv_case(zero, sparse::deterministic_vector<T>(zero.ncols(), 12u), "zero_nnz",
                  atol, rtol);
  check_spmv_case(empty_rows, sparse::deterministic_vector<T>(empty_rows.ncols(), 13u),
                  "empty_rows", atol, rtol);
  check_spmv_case(dup, sparse::deterministic_vector<T>(dup.ncols(), 14u), "duplicates",
                  atol, rtol);
  check_spmv_case(long_rows, sparse::deterministic_vector<T>(long_rows.ncols(), 15u),
                  "long_rows", atol, rtol);
  check_spmv_case(skewed, sparse::deterministic_vector<T>(skewed.ncols(), 16u), "skewed",
                  atol, rtol);

  for (const auto* candidate : {&rect, &zero, &zero_rows, &empty_rows, &dup}) {
    for (sparse::Index width : {1, 8, 32, 128}) {
      const auto b = dense_features<T>(candidate->ncols(), width, 42u);
      const auto ref = sparse::cpu_spmm(*candidate, b, width);
      if (include_custom_backends()) {
        std::vector<T> thread_c;
        std::vector<T> warp_c;
        sparse::cuda_spmm_host(sparse::SpmmSchedule::ThreadPerRow, *candidate, b, width,
                               thread_c);
        sparse::cuda_spmm_host(sparse::SpmmSchedule::WarpPerRow, *candidate, b, width, warp_c);
        CHECK(sparse::compare_spmm(*candidate, b, width, ref, thread_c, atol, rtol).passed);
        CHECK(sparse::compare_spmm(*candidate, b, width, ref, warp_c, atol, rtol).passed);
      }
      if (include_cusparse_backend()) {
        std::vector<T> cusparse_c;
        sparse::cusparse_spmm_host(*candidate, b, width, cusparse_c);
        CHECK(sparse::compare_spmm(*candidate, b, width, ref, cusparse_c, atol, rtol).passed);
        if (candidate->nnz() == 0) {
          for (T value : cusparse_c) {
            CHECK(value == T(0));
          }
        }
      }
    }
  }

  for (sparse::Index width : {1, 16, 64}) {
    if (include_custom_backends()) {
      const auto b_long = dense_features<T>(long_rows.ncols(), width, 8u);
      const auto ref_long = sparse::cpu_spmm(long_rows, b_long, width);
      std::vector<T> warp_c;
      sparse::cuda_spmm_host(sparse::SpmmSchedule::WarpPerRow, long_rows, b_long, width, warp_c);
      CHECK(sparse::compare_spmm(long_rows, b_long, width, ref_long, warp_c, atol, rtol).passed);

      const auto b_skew = dense_features<T>(skewed.ncols(), width, 9u);
      const auto ref_skew = sparse::cpu_spmm(skewed, b_skew, width);
      std::vector<T> thread_c;
      sparse::cuda_spmm_host(sparse::SpmmSchedule::ThreadPerRow, skewed, b_skew, width, thread_c);
      CHECK(sparse::compare_spmm(skewed, b_skew, width, ref_skew, thread_c, atol, rtol).passed);
    }
    if (include_cusparse_backend()) {
      const auto b_long = dense_features<T>(long_rows.ncols(), width, 8u);
      const auto ref_long = sparse::cpu_spmm(long_rows, b_long, width);
      std::vector<T> cusparse_c;
      sparse::cusparse_spmm_host(long_rows, b_long, width, cusparse_c);
      CHECK(sparse::compare_spmm(long_rows, b_long, width, ref_long, cusparse_c, atol, rtol)
                .passed);
    }
  }

  std::vector<T> aliased = dense_features<T>(rect.ncols(), 4, 3u);
  std::vector<T> invalid_out;
  const auto invalid_b = dense_features<T>(rect.ncols(), 1, 4u);
  if (include_custom_backends()) {
    EXPECT_THROW(
        sparse::cuda_spmm_host(sparse::SpmmSchedule::ThreadPerRow, rect, aliased, 4, aliased));
    EXPECT_THROW(
        sparse::cuda_spmm_host(sparse::SpmmSchedule::WarpPerRow, rect, aliased, 4, aliased));
    EXPECT_THROW(sparse::cuda_spmm_host(sparse::SpmmSchedule::ThreadPerRow, rect, invalid_b, 0,
                                        invalid_out));
  }
  if (include_cusparse_backend()) {
    EXPECT_THROW(sparse::cusparse_spmm_host(rect, aliased, 4, aliased));
    EXPECT_THROW(sparse::cusparse_spmm_host(rect, invalid_b, -1, invalid_out));
  }
  sparse_test::pass();
}
#endif

}  // namespace

int main(int argc, char** argv) {
  try {
    g_backend_group = parse_args(argc, argv);
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }

  if (!sparse::cuda_compiled()) {
    std::cout << "SKIPPED: GPU SpMM/DSL tests require a CUDA-enabled build.\n";
    return kSkipReturnCode;
  }
  if (!sparse::cuda_device_available()) {
    std::cout << "SKIPPED: GPU SpMM/DSL tests require a CUDA device.\n";
    return kSkipReturnCode;
  }

#ifdef SPARSE_HAS_CUDA
  std::cout << "CUDA device: " << sparse::cuda_device_name() << "\n";
  std::cout << "Backend group: " << backend_group_name(g_backend_group) << "\n";
  try {
    check_gpu_spmm_and_dsl<float>();
    check_gpu_spmm_and_dsl<double>();
  } catch (const std::exception& ex) {
    sparse_test::fail(std::string("unhandled exception: ") + ex.what());
  }
  std::cout << "GPU SpMM/DSL tests: " << sparse_test::ctx().checks << " checks, "
            << sparse_test::ctx().failures << " failures\n";
  return sparse_test::ctx().failures == 0 ? 0 : 1;
#else
  std::cout << "SKIPPED: GPU SpMM/DSL tests require a CUDA-enabled build.\n";
  return kSkipReturnCode;
#endif
}

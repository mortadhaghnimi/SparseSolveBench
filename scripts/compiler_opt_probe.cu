// Compiler-flag probe for generated CSR SpMV. Not a schedule experiment.
#include "dsl_generated_spmv.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

namespace {

void check(cudaError_t status, const char* expr) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s: %s\n", expr, cudaGetErrorString(status));
    std::exit(1);
  }
}

struct Case {
  const char* name;
  sparse::Index nrows;
  sparse::Index ncols;
  std::vector<sparse::Index> offsets;
  std::vector<sparse::Index> cols;
  std::vector<double> values;
  std::vector<double> x;
};

Case smoke_case() {
  Case item;
  item.name = "smoke_3x3";
  item.nrows = 3;
  item.ncols = 3;
  item.offsets = {0, 2, 3, 5};
  item.cols = {0, 2, 1, 0, 2};
  item.values = {2.0, 1.0, 3.0, 4.0, 5.0};
  item.x = {1.0, 2.0, 3.0};
  return item;
}

Case poisson_case(int grid_n) {
  Case item;
  item.name = grid_n == 16 ? "poisson16" : "poisson32";
  item.nrows = grid_n * grid_n;
  item.ncols = item.nrows;
  item.offsets.assign(static_cast<std::size_t>(item.nrows) + 1, 0);
  for (int i = 0; i < grid_n; ++i) {
    for (int j = 0; j < grid_n; ++j) {
      const int row = i * grid_n + j;
      if (i > 0) {
        item.cols.push_back(row - grid_n);
        item.values.push_back(-1.0);
      }
      if (j > 0) {
        item.cols.push_back(row - 1);
        item.values.push_back(-1.0);
      }
      item.cols.push_back(row);
      item.values.push_back(4.0);
      if (j + 1 < grid_n) {
        item.cols.push_back(row + 1);
        item.values.push_back(-1.0);
      }
      if (i + 1 < grid_n) {
        item.cols.push_back(row + grid_n);
        item.values.push_back(-1.0);
      }
      item.offsets[static_cast<std::size_t>(row) + 1] =
          static_cast<sparse::Index>(item.cols.size());
    }
  }
  item.x.resize(static_cast<std::size_t>(item.ncols));
  for (int i = 0; i < item.ncols; ++i) {
    item.x[static_cast<std::size_t>(i)] = 0.25 + 0.01 * static_cast<double>(i % 17);
  }
  return item;
}

std::vector<double> cpu_spmv(const Case& item) {
  std::vector<double> y(static_cast<std::size_t>(item.nrows), 0.0);
  for (sparse::Index row = 0; row < item.nrows; ++row) {
    double sum = 0.0;
    for (sparse::Index k = item.offsets[static_cast<std::size_t>(row)];
         k < item.offsets[static_cast<std::size_t>(row) + 1]; ++k) {
      sum += item.values[static_cast<std::size_t>(k)] *
             item.x[static_cast<std::size_t>(item.cols[static_cast<std::size_t>(k)])];
    }
    y[static_cast<std::size_t>(row)] = sum;
  }
  return y;
}

int run_case(const Case& item, int warmup, int repeats) {
  const auto reference = cpu_spmv(item);
  sparse::Index* d_offsets = nullptr;
  sparse::Index* d_cols = nullptr;
  double* d_values = nullptr;
  double* d_x = nullptr;
  double* d_y = nullptr;
  check(cudaMalloc(&d_offsets, item.offsets.size() * sizeof(sparse::Index)), "malloc offsets");
  check(cudaMalloc(&d_cols, item.cols.size() * sizeof(sparse::Index)), "malloc cols");
  check(cudaMalloc(&d_values, item.values.size() * sizeof(double)), "malloc values");
  check(cudaMalloc(&d_x, item.x.size() * sizeof(double)), "malloc x");
  check(cudaMalloc(&d_y, reference.size() * sizeof(double)), "malloc y");
  check(cudaMemcpy(d_offsets, item.offsets.data(), item.offsets.size() * sizeof(sparse::Index),
                   cudaMemcpyHostToDevice),
        "copy offsets");
  check(cudaMemcpy(d_cols, item.cols.data(), item.cols.size() * sizeof(sparse::Index),
                   cudaMemcpyHostToDevice),
        "copy cols");
  check(cudaMemcpy(d_values, item.values.data(), item.values.size() * sizeof(double),
                   cudaMemcpyHostToDevice),
        "copy values");
  check(cudaMemcpy(d_x, item.x.data(), item.x.size() * sizeof(double), cudaMemcpyHostToDevice),
        "copy x");

  const int block = sparse::dsl::k_dsl_spmv_thread_block;
  const int grid = static_cast<int>((item.nrows + block - 1) / block);
  auto launch = [&]() {
    sparse::dsl::dsl_spmv_thread<double><<<grid, block>>>(
        item.nrows, d_offsets, d_cols, d_values, d_x, d_y);
  };

  for (int i = 0; i < warmup; ++i) {
    launch();
  }
  check(cudaDeviceSynchronize(), "warmup sync");
  check(cudaGetLastError(), "warmup launch");
  launch();
  check(cudaGetLastError(), "correctness launch");
  check(cudaDeviceSynchronize(), "correctness sync");

  std::vector<double> y(reference.size(), 0.0);
  check(cudaMemcpy(y.data(), d_y, y.size() * sizeof(double), cudaMemcpyDeviceToHost), "copy y");
  bool ok = true;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double err = std::fabs(y[i] - reference[i]);
    if (err > max_abs) {
      max_abs = err;
    }
    ok = ok && err <= 1e-12;
  }

  cudaEvent_t start;
  cudaEvent_t stop;
  check(cudaEventCreate(&start), "event start");
  check(cudaEventCreate(&stop), "event stop");
  std::vector<float> samples;
  samples.reserve(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    check(cudaEventRecord(start), "record start");
    launch();
    check(cudaEventRecord(stop), "record stop");
    check(cudaEventSynchronize(stop), "sync stop");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    samples.push_back(ms);
  }
  float median = samples[static_cast<std::size_t>(repeats / 2)];
  for (int i = 0; i < repeats; ++i) {
    for (int j = i + 1; j < repeats; ++j) {
      if (samples[static_cast<std::size_t>(j)] < samples[static_cast<std::size_t>(i)]) {
        const float tmp = samples[static_cast<std::size_t>(i)];
        samples[static_cast<std::size_t>(i)] = samples[static_cast<std::size_t>(j)];
        samples[static_cast<std::size_t>(j)] = tmp;
      }
    }
  }
  median = samples[static_cast<std::size_t>(repeats / 2)];

  std::printf(
      "case=%s nrows=%d nnz=%d warmup=%d repeats=%d correctness=%d max_abs=%.17g "
      "kernel_event_median_ms=%.9g\n",
      item.name, static_cast<int>(item.nrows), static_cast<int>(item.cols.size()), warmup,
      repeats, ok ? 1 : 0, max_abs, static_cast<double>(median));

  cudaFree(d_offsets);
  cudaFree(d_cols);
  cudaFree(d_values);
  cudaFree(d_x);
  cudaFree(d_y);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  int warmup = 5;
  int repeats = 20;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
      repeats = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  if (warmup < 0 || repeats < 1) {
    std::fprintf(stderr, "warmup must be >= 0 and repeats must be >= 1\n");
    return 1;
  }
  int status = 0;
  status |= run_case(smoke_case(), warmup, repeats);
  status |= run_case(poisson_case(16), warmup, repeats);
  status |= run_case(poisson_case(32), warmup, repeats);
  return status;
}

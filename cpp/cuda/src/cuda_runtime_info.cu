#include "sparse/backend.hpp"
#include "sparse/cuda_check.hpp"
#include "sparse/cuda_spmv.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/exception.hpp"

#include <cuda_runtime.h>

namespace sparse {

bool cuda_compiled() { return true; }

int cuda_device_count() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return count;
}

bool cuda_device_available() { return cuda_device_count() > 0; }

std::string cuda_device_name(int device) {
  if (device < 0 || device >= cuda_device_count()) {
    throw SparseError("cuda_device_name: invalid device index");
  }
  cudaDeviceProp prop{};
  SPARSE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return std::string(prop.name);
}

int cuda_runtime_version() {
  int version = 0;
  const cudaError_t status = cudaRuntimeGetVersion(&version);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return version;
}

int cuda_driver_version() {
  int version = 0;
  const cudaError_t status = cudaDriverGetVersion(&version);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return version;
}

int cuda_device_compute_major(int device) {
  if (device < 0 || device >= cuda_device_count()) {
    return 0;
  }
  cudaDeviceProp prop{};
  SPARSE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return prop.major;
}

int cuda_device_compute_minor(int device) {
  if (device < 0 || device >= cuda_device_count()) {
    return 0;
  }
  cudaDeviceProp prop{};
  SPARSE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return prop.minor;
}

std::string cuda_compiled_architectures() {
#ifdef SPARSE_CUDA_ARCHITECTURES
  return std::string(SPARSE_CUDA_ARCHITECTURES);
#else
  return "unknown";
#endif
}

bool backend_available(Backend backend) {
  if (backend == Backend::Cpu) {
    return true;
  }
  if (!is_gpu_backend(backend) || std::string(backend_name(backend)) == "unknown") {
    return false;
  }
  return cuda_device_available();
}

template <typename T>
void spmv(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
          std::vector<T>& y) {
  if (backend == Backend::Cpu) {
    cpu_spmv(matrix, x, y);
    return;
  }
  if (!cuda_device_available()) {
    throw SparseError(std::string("GPU backend '") + backend_name(backend) +
                      "' requires a CUDA device");
  }
  cuda_spmv_host(backend, matrix, x, y);
}

template void spmv<float>(Backend, const CsrMatrix<float>&, const std::vector<float>&,
                          std::vector<float>&);
template void spmv<double>(Backend, const CsrMatrix<double>&, const std::vector<double>&,
                           std::vector<double>&);

}  // namespace sparse

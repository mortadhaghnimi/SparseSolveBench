#include "sparse/backend.hpp"
#include "sparse/cpu_spmv.hpp"
#include "sparse/exception.hpp"

namespace sparse {

bool cuda_compiled() { return false; }

bool cuda_device_available() { return false; }

int cuda_device_count() { return 0; }

std::string cuda_device_name(int) {
  throw SparseError("CUDA support was not compiled into this build");
}

int cuda_runtime_version() { return 0; }
int cuda_driver_version() { return 0; }
int cuda_device_compute_major(int) { return 0; }
int cuda_device_compute_minor(int) { return 0; }

std::string cuda_compiled_architectures() { return "none"; }

bool backend_available(Backend backend) { return backend == Backend::Cpu; }


template <typename T>
void spmv(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
          std::vector<T>& y) {
  if (backend != Backend::Cpu) {
    throw SparseError(std::string("Backend '") + backend_name(backend) +
                      "' is unavailable in a CPU-only build");
  }
  cpu_spmv(matrix, x, y);
}

template void spmv<float>(Backend, const CsrMatrix<float>&, const std::vector<float>&,
                          std::vector<float>&);
template void spmv<double>(Backend, const CsrMatrix<double>&, const std::vector<double>&,
                           std::vector<double>&);

}  // namespace sparse

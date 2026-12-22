#pragma once

#include "sparse/csr_matrix.hpp"
#include "sparse/types.hpp"

#include <string>
#include <vector>

namespace sparse {

bool cuda_compiled();
bool cuda_device_available();
int cuda_device_count();
std::string cuda_device_name(int device = 0);
int cuda_runtime_version();
int cuda_driver_version();
int cuda_device_compute_major(int device = 0);
int cuda_device_compute_minor(int device = 0);
std::string cuda_compiled_architectures();
std::string host_cpu_name();

bool backend_available(Backend backend);

template <typename T>
void spmv(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
          std::vector<T>& y);

}  // namespace sparse

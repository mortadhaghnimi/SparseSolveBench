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
std::string host_cpu_name();

bool backend_available(Backend backend);

template <typename T>
void spmv(Backend backend, const CsrMatrix<T>& matrix, const std::vector<T>& x,
          std::vector<T>& y);

}  // namespace sparse

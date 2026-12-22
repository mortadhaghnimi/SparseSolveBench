#pragma once

#include "sparse/csr_matrix.hpp"

#include <string>

namespace sparse {

// Load a real sparse Matrix Market file into FP64 CSR.
// Supported: coordinate integer/real/pattern, general/symmetric/skew-symmetric/hermitian.
CsrMatrix<double> load_matrix_market(const std::string& path);

template <typename T>
CsrMatrix<T> load_matrix_market_as(const std::string& path) {
  return load_matrix_market(path).cast<T>();
}

}  // namespace sparse

#pragma once

#include <stdexcept>
#include <string>

namespace sparse {

class SparseError : public std::runtime_error {
 public:
  explicit SparseError(const std::string& message) : std::runtime_error(message) {}
};

}  // namespace sparse

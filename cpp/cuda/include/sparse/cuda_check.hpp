#pragma once

#include "sparse/exception.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>

#include <sstream>
#include <string>

namespace sparse {

inline void cuda_check(cudaError_t status, const char* expr, const char* file, int line) {
  if (status != cudaSuccess) {
    std::ostringstream msg;
    msg << "CUDA error at " << file << ":" << line << " (" << expr
        << "): " << cudaGetErrorString(status);
    throw SparseError(msg.str());
  }
}

inline void cusparse_check(cusparseStatus_t status, const char* expr, const char* file,
                           int line) {
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::ostringstream msg;
    msg << "cuSPARSE error at " << file << ":" << line << " (" << expr
        << "): " << cusparseGetErrorString(status);
    throw SparseError(msg.str());
  }
}

#define SPARSE_CUDA_CHECK(expr) ::sparse::cuda_check((expr), #expr, __FILE__, __LINE__)
#define SPARSE_CUSPARSE_CHECK(expr) \
  ::sparse::cusparse_check((expr), #expr, __FILE__, __LINE__)

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count) { allocate(count); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), count_(other.count_) {
    other.ptr_ = nullptr;
    other.count_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      count_ = other.count_;
      other.ptr_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  ~DeviceBuffer() { reset(); }

  void allocate(std::size_t count) {
    reset();
    count_ = count;
    if (count_ == 0) {
      ptr_ = nullptr;
      return;
    }
    SPARSE_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
  }

  void reset() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
    }
    count_ = 0;
  }

  T* get() { return ptr_; }
  const T* get() const { return ptr_; }
  std::size_t size() const { return count_; }

  void copy_from_host(const T* host, std::size_t count) {
    if (count != count_) {
      throw SparseError("DeviceBuffer::copy_from_host size mismatch");
    }
    if (count == 0) {
      return;
    }
    SPARSE_CUDA_CHECK(
        cudaMemcpy(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice));
  }

  void copy_to_host(T* host, std::size_t count) const {
    if (count != count_) {
      throw SparseError("DeviceBuffer::copy_to_host size mismatch");
    }
    if (count == 0) {
      return;
    }
    SPARSE_CUDA_CHECK(
        cudaMemcpy(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
  }

 private:
  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

class CudaEvent {
 public:
  CudaEvent() { SPARSE_CUDA_CHECK(cudaEventCreate(&event_)); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  ~CudaEvent() {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
    }
  }
  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

}  // namespace sparse

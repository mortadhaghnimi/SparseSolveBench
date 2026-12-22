#pragma once

#include "sparse/csr_matrix.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace sparse {
namespace sha256_detail {

inline std::uint32_t rotr(std::uint32_t x, std::uint32_t n) {
  return (x >> n) | (x << (32u - n));
}

inline void transform(std::uint32_t state[8], const std::uint8_t block[64]) {
  static const std::uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
      0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
      0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
      0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
      0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

  std::uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
           (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<std::uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const std::uint32_t ch = (e & f) ^ ((~e) & g);
    const std::uint32_t temp1 = h + S1 + ch + k[i] + w[i];
    const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temp2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

}  // namespace sha256_detail

inline std::string sha256_hex(const void* data, std::size_t size) {
  std::uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint8_t block[64];
  std::size_t offset = 0;
  while (offset + 64 <= size) {
    sha256_detail::transform(state, bytes + offset);
    offset += 64;
  }
  const std::size_t remain = size - offset;
  std::memcpy(block, bytes + offset, remain);
  block[remain] = 0x80u;
  if (remain >= 56) {
    std::memset(block + remain + 1, 0, 63 - remain);
    sha256_detail::transform(state, block);
    std::memset(block, 0, 56);
  } else {
    std::memset(block + remain + 1, 0, 55 - remain);
  }
  const std::uint64_t bits = static_cast<std::uint64_t>(size) * 8u;
  for (int i = 0; i < 8; ++i) {
    block[63 - i] = static_cast<std::uint8_t>((bits >> (8 * i)) & 0xffu);
  }
  sha256_detail::transform(state, block);

  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (std::uint32_t word : state) {
    out << std::setw(8) << word;
  }
  return out.str();
}

inline std::string sha256_hex(const std::string& text) {
  return sha256_hex(text.data(), text.size());
}

inline std::string sha256_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return "";
  }
  std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                          std::istreambuf_iterator<char>());
  return sha256_hex(bytes.data(), bytes.size());
}

inline bool host_is_little_endian() {
  const std::uint16_t value = 1;
  return *reinterpret_cast<const std::uint8_t*>(&value) == 1;
}

template <typename UInt>
void append_le_uint(std::vector<std::uint8_t>& bytes, UInt value) {
  for (std::size_t i = 0; i < sizeof(UInt); ++i) {
    bytes.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & static_cast<UInt>(0xff)));
  }
}

template <typename T>
void append_le_scalar(std::vector<std::uint8_t>& bytes, T value) {
  std::uint8_t raw[sizeof(T)];
  std::memcpy(raw, &value, sizeof(T));
  if (host_is_little_endian()) {
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
    return;
  }
  for (std::size_t i = 0; i < sizeof(T); ++i) {
    bytes.push_back(raw[sizeof(T) - 1 - i]);
  }
}

// SHA-256 of a CSR payload with little-endian 32-bit indices and IEEE-754 values.
// The digest depends on working precision because FP32 and FP64 values differ.
template <typename T>
std::string csr_fingerprint(const CsrMatrix<T>& matrix) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(16 + static_cast<std::size_t>(matrix.nrows() + 1) * 4u +
                static_cast<std::size_t>(matrix.nnz()) * (4u + sizeof(T)));
  append_le_uint(bytes, static_cast<std::uint32_t>(matrix.nrows()));
  append_le_uint(bytes, static_cast<std::uint32_t>(matrix.ncols()));
  append_le_uint(bytes, static_cast<std::uint32_t>(matrix.nnz()));
  for (Index value : matrix.row_offsets()) {
    append_le_uint(bytes, static_cast<std::uint32_t>(value));
  }
  for (Index value : matrix.col_indices()) {
    append_le_uint(bytes, static_cast<std::uint32_t>(value));
  }
  for (T value : matrix.values()) {
    append_le_scalar(bytes, value);
  }
  return sha256_hex(bytes.data(), bytes.size());
}

}  // namespace sparse

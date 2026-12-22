#pragma once

#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace sparse_test {

struct TestContext {
  int failures = 0;
  int checks = 0;
  std::string current;
};

inline TestContext& ctx() {
  static TestContext context;
  return context;
}

inline void begin(const std::string& name) {
  ctx().current = name;
  std::cout << "[ RUN      ] " << name << "\n";
}

inline void pass() { std::cout << "[       OK ] " << ctx().current << "\n"; }

inline void fail(const std::string& message) {
  ++ctx().failures;
  std::cout << "[  FAILED  ] " << ctx().current << ": " << message << "\n";
}

inline void check(bool condition, const std::string& message) {
  ++ctx().checks;
  if (!condition) {
    fail(message);
  }
}

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& message) {
  ++ctx().checks;
  try {
    fn();
    fail(message + " (no exception)");
  } catch (const std::exception&) {
    // expected
  }
}

template <typename T>
bool nearly_equal(T a, T b, T atol, T rtol) {
  return std::abs(a - b) <= atol + rtol * std::abs(b);
}

}  // namespace sparse_test

#define CHECK(cond) ::sparse_test::check(static_cast<bool>(cond), #cond)
#define CHECK_MSG(cond, msg) ::sparse_test::check(static_cast<bool>(cond), (msg))
#define EXPECT_THROW(expr) \
  ::sparse_test::expect_throw([&]() { expr; }, #expr)

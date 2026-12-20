// Minimal test harness. Each test file calls its test functions from main and returns
// check::summary(), which is nonzero when a check failed.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>

#include "cg/math.h"

namespace check {

inline int& failures() {
  static int f = 0;
  return f;
}
inline int& passes() {
  static int p = 0;
  return p;
}

inline void report(bool ok, const char* what, const char* file, int line, const std::string& detail = "") {
  if (ok) {
    ++passes();
    return;
  }
  ++failures();
  std::printf("FAILED %s:%d  %s %s\n", file, line, what, detail.c_str());
}

inline std::string str(double a, double b) {
  char buf[96];
  std::snprintf(buf, sizeof buf, "(%.12g vs %.12g)", a, b);
  return buf;
}

inline double dist(cg::Vec2 a, cg::Vec2 b) { return cg::length(a - b); }
inline double dist(cg::Vec3 a, cg::Vec3 b) { return cg::length(a - b); }
inline double dist(const cg::Mat4& a, const cg::Mat4& b) {
  double d = 0;
  for (int i = 0; i < 16; ++i) d = std::max(d, std::fabs(a.m[i] - b.m[i]));
  return d;
}
inline double dist(const cg::Mat3& a, const cg::Mat3& b) {
  double d = 0;
  for (int i = 0; i < 9; ++i) d = std::max(d, std::fabs(a.m[i] - b.m[i]));
  return d;
}

inline int summary(const char* name) {
  std::printf("%s: %d checks passed, %d failed\n", name, passes(), failures());
  return failures() > 0 ? 1 : 0;
}

}  // namespace check

#define CHECK(...) check::report((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) \
  check::report(std::fabs(double(a) - double(b)) <= (tol), #a " ~ " #b, __FILE__, __LINE__, check::str(a, b))
#define CHECK_CLOSE(a, b, tol) \
  check::report(check::dist((a), (b)) <= (tol), #a " ~ " #b, __FILE__, __LINE__, check::str(check::dist((a), (b)), 0))

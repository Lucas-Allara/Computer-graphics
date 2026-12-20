// Vectors and matrices. Matrices are stored column-major, as in OpenGL, so m[c * N + r] is the
// entry in row r and column c, and points are column vectors.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace cg {

constexpr double kPi = 3.14159265358979323846;

inline double radians(double degrees) { return degrees * kPi / 180.0; }
inline double degrees(double radians) { return radians * 180.0 / kPi; }
inline double clamp(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

struct Vec2 {
  double x = 0, y = 0;
  constexpr Vec2() = default;
  constexpr Vec2(double x, double y) : x(x), y(y) {}
  double& operator[](int i) { return i == 0 ? x : y; }
  double operator[](int i) const { return i == 0 ? x : y; }
};

struct Vec3 {
  double x = 0, y = 0, z = 0;
  constexpr Vec3() = default;
  constexpr Vec3(double x, double y, double z) : x(x), y(y), z(z) {}
  constexpr explicit Vec3(double s) : x(s), y(s), z(s) {}
  double& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
  double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

struct Vec4 {
  double x = 0, y = 0, z = 0, w = 0;
  constexpr Vec4() = default;
  constexpr Vec4(double x, double y, double z, double w) : x(x), y(y), z(z), w(w) {}
  constexpr Vec4(const Vec3& v, double w) : x(v.x), y(v.y), z(v.z), w(w) {}
  constexpr Vec3 xyz() const { return {x, y, z}; }
  double& operator[](int i) { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
  double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
};

// Vec2
constexpr Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
constexpr Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
constexpr Vec2 operator-(Vec2 a) { return {-a.x, -a.y}; }
constexpr Vec2 operator*(Vec2 a, double s) { return {a.x * s, a.y * s}; }
constexpr Vec2 operator*(double s, Vec2 a) { return a * s; }
constexpr Vec2 operator/(Vec2 a, double s) { return {a.x / s, a.y / s}; }
inline Vec2& operator+=(Vec2& a, Vec2 b) { return a = a + b; }
inline Vec2& operator-=(Vec2& a, Vec2 b) { return a = a - b; }
inline Vec2& operator*=(Vec2& a, double s) { return a = a * s; }
constexpr double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
// z component of the 3D cross product, twice the signed area of the triangle (0, a, b).
constexpr double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
inline double length(Vec2 a) { return std::sqrt(dot(a, a)); }
inline Vec2 normalize(Vec2 a) { return a / length(a); }
// Rotation by +90 degrees.
constexpr Vec2 perp(Vec2 a) { return {-a.y, a.x}; }

// Vec3
constexpr Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
constexpr Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
constexpr Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
constexpr Vec3 operator*(double s, Vec3 a) { return a * s; }
// Component-wise product, used for colors (light intensity times material coefficient).
constexpr Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
constexpr Vec3 operator/(Vec3 a, double s) { return {a.x / s, a.y / s, a.z / s}; }
inline Vec3& operator+=(Vec3& a, Vec3 b) { return a = a + b; }
inline Vec3& operator-=(Vec3& a, Vec3 b) { return a = a - b; }
inline Vec3& operator*=(Vec3& a, double s) { return a = a * s; }
inline Vec3& operator*=(Vec3& a, Vec3 b) { return a = a * b; }
constexpr double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
constexpr Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) { return a / length(a); }
inline Vec3 min(Vec3 a, Vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 max(Vec3 a, Vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline double max_component(Vec3 a) { return std::max(a.x, std::max(a.y, a.z)); }
inline Vec3 abs(Vec3 a) { return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }
inline Vec3 clamp(Vec3 a, double lo, double hi) {
  return {clamp(a.x, lo, hi), clamp(a.y, lo, hi), clamp(a.z, lo, hi)};
}
// Mirror direction d about the unit normal n, keeping its tangent part and negating its normal part.
constexpr Vec3 reflect(Vec3 d, Vec3 n) { return d - n * (2.0 * dot(d, n)); }
// Snell's law for a unit direction d entering a medium through the unit normal n (facing d),
// with eta the ratio of indices of refraction. Returns false on total internal reflection.
inline bool refract(Vec3 d, Vec3 n, double eta, Vec3& out) {
  double c = -dot(d, n);
  double k = 1.0 - eta * eta * (1.0 - c * c);
  if (k < 0.0) return false;
  out = d * eta + n * (eta * c - std::sqrt(k));
  return true;
}

// Vec4
constexpr Vec4 operator+(Vec4 a, Vec4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
constexpr Vec4 operator-(Vec4 a, Vec4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
constexpr Vec4 operator*(Vec4 a, double s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
constexpr Vec4 operator*(double s, Vec4 a) { return a * s; }
constexpr double dot(Vec4 a, Vec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

template <class T>
T lerp(const T& a, const T& b, double t) { return a * (1.0 - t) + b * t; }

struct Mat2 {
  std::array<double, 4> m{1, 0, 0, 1};
  double& operator()(int r, int c) { return m[c * 2 + r]; }
  double operator()(int r, int c) const { return m[c * 2 + r]; }
  static Mat2 identity() { return Mat2{}; }
  static Mat2 from_rows(double a, double b, double c, double d) {
    Mat2 r;
    r.m = {a, c, b, d};
    return r;
  }
};

struct Mat3 {
  std::array<double, 9> m{1, 0, 0, 0, 1, 0, 0, 0, 1};
  double& operator()(int r, int c) { return m[c * 3 + r]; }
  double operator()(int r, int c) const { return m[c * 3 + r]; }
  static Mat3 identity() { return Mat3{}; }
  static Mat3 from_rows(Vec3 r0, Vec3 r1, Vec3 r2) {
    Mat3 a;
    for (int c = 0; c < 3; ++c) {
      a(0, c) = r0[c];
      a(1, c) = r1[c];
      a(2, c) = r2[c];
    }
    return a;
  }
  static Mat3 from_columns(Vec3 c0, Vec3 c1, Vec3 c2) {
    Mat3 a;
    for (int r = 0; r < 3; ++r) {
      a(r, 0) = c0[r];
      a(r, 1) = c1[r];
      a(r, 2) = c2[r];
    }
    return a;
  }
};

struct Mat4 {
  std::array<double, 16> m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  double& operator()(int r, int c) { return m[c * 4 + r]; }
  double operator()(int r, int c) const { return m[c * 4 + r]; }
  static Mat4 identity() { return Mat4{}; }
  static Mat4 from_rows(Vec4 r0, Vec4 r1, Vec4 r2, Vec4 r3) {
    Mat4 a;
    for (int c = 0; c < 4; ++c) {
      a(0, c) = r0[c];
      a(1, c) = r1[c];
      a(2, c) = r2[c];
      a(3, c) = r3[c];
    }
    return a;
  }
};

inline Vec2 operator*(const Mat2& a, Vec2 v) {
  return {a(0, 0) * v.x + a(0, 1) * v.y, a(1, 0) * v.x + a(1, 1) * v.y};
}
inline Mat2 operator*(const Mat2& a, const Mat2& b) {
  Mat2 r;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) r(i, j) = a(i, 0) * b(0, j) + a(i, 1) * b(1, j);
  return r;
}
inline double determinant(const Mat2& a) { return a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0); }

inline Mat3 operator*(const Mat3& a, const Mat3& b) {
  Mat3 r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += a(i, k) * b(k, j);
      r(i, j) = s;
    }
  return r;
}
inline Vec3 operator*(const Mat3& a, Vec3 v) {
  return {a(0, 0) * v.x + a(0, 1) * v.y + a(0, 2) * v.z,
          a(1, 0) * v.x + a(1, 1) * v.y + a(1, 2) * v.z,
          a(2, 0) * v.x + a(2, 1) * v.y + a(2, 2) * v.z};
}
inline Mat3 transpose(const Mat3& a) {
  Mat3 r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r(i, j) = a(j, i);
  return r;
}
inline double determinant(const Mat3& a) {
  return a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) -
         a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) +
         a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
}
Mat3 inverse(const Mat3& a);

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
  Mat4 r;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += a(i, k) * b(k, j);
      r(i, j) = s;
    }
  return r;
}
inline Vec4 operator*(const Mat4& a, Vec4 v) {
  Vec4 r;
  for (int i = 0; i < 4; ++i) r[i] = a(i, 0) * v.x + a(i, 1) * v.y + a(i, 2) * v.z + a(i, 3) * v.w;
  return r;
}
inline Mat4 transpose(const Mat4& a) {
  Mat4 r;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) r(i, j) = a(j, i);
  return r;
}
Mat4 inverse(const Mat4& a);
inline Mat3 upper_left(const Mat4& a) {
  Mat3 r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r(i, j) = a(i, j);
  return r;
}
// A position has homogeneous coordinate 1 and is moved by translations; a direction has 0 and is not.
inline Vec3 transform_point(const Mat4& a, Vec3 p) { return (a * Vec4(p, 1.0)).xyz(); }
inline Vec3 transform_direction(const Mat4& a, Vec3 d) { return (a * Vec4(d, 0.0)).xyz(); }

// Two unit vectors that complete n to a right-handed orthonormal basis (Duff et al. 2017).
inline void orthonormal_basis(Vec3 n, Vec3& t, Vec3& b) {
  double sign = std::copysign(1.0, n.z);
  double a = -1.0 / (sign + n.z);
  double c = n.x * n.y * a;
  t = {1.0 + sign * n.x * n.x * a, sign * c, -sign * n.x};
  b = {c, sign + n.y * n.y * a, -n.y};
}

}  // namespace cg

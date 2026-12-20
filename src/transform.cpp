#include "cg/transform.h"

#include <stdexcept>
#include <utility>

namespace cg {

namespace {

// Gauss-Jordan elimination with partial pivoting on an N x N column-major matrix.
template <int N>
std::array<double, N * N> invert(const std::array<double, N * N>& in) {
  double a[N][2 * N];
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c) {
      a[r][c] = in[c * N + r];
      a[r][N + c] = (r == c) ? 1.0 : 0.0;
    }
  for (int c = 0; c < N; ++c) {
    int pivot = c;
    for (int r = c + 1; r < N; ++r)
      if (std::fabs(a[r][c]) > std::fabs(a[pivot][c])) pivot = r;
    if (std::fabs(a[pivot][c]) < 1e-300) throw std::runtime_error("singular matrix");
    if (pivot != c)
      for (int k = 0; k < 2 * N; ++k) std::swap(a[c][k], a[pivot][k]);
    double inv = 1.0 / a[c][c];
    for (int k = 0; k < 2 * N; ++k) a[c][k] *= inv;
    for (int r = 0; r < N; ++r) {
      if (r == c) continue;
      double f = a[r][c];
      if (f == 0.0) continue;
      for (int k = 0; k < 2 * N; ++k) a[r][k] -= f * a[c][k];
    }
  }
  std::array<double, N * N> out;
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c) out[c * N + r] = a[r][N + c];
  return out;
}

}  // namespace

Mat3 inverse(const Mat3& a) {
  Mat3 r;
  r.m = invert<3>(a.m);
  return r;
}

Mat4 inverse(const Mat4& a) {
  Mat4 r;
  r.m = invert<4>(a.m);
  return r;
}

// ---------------------------------------------------------------------------------------- 2D

Mat3 translate2(Vec2 t) {
  Mat3 m;
  m(0, 2) = t.x;
  m(1, 2) = t.y;
  return m;
}

Mat3 rotate2(double angle) {
  double c = std::cos(angle), s = std::sin(angle);
  return Mat3::from_rows({c, -s, 0}, {s, c, 0}, {0, 0, 1});
}

Mat3 scale2(Vec2 s) { return Mat3::from_rows({s.x, 0, 0}, {0, s.y, 0}, {0, 0, 1}); }

Mat3 shear2(double kx, double ky) { return Mat3::from_rows({1, kx, 0}, {ky, 1, 0}, {0, 0, 1}); }

Mat3 reflect2_x() { return scale2({1, -1}); }
Mat3 reflect2_y() { return scale2({-1, 1}); }

Mat3 trs2(Vec2 position, double rotation, double s) {
  return translate2(position) * rotate2(rotation) * scale2({s, s});
}

Vec2 transform_point2(const Mat3& m, Vec2 p) {
  Vec3 r = m * Vec3(p.x, p.y, 1.0);
  return {r.x, r.y};
}

Vec2 transform_direction2(const Mat3& m, Vec2 d) {
  Vec3 r = m * Vec3(d.x, d.y, 0.0);
  return {r.x, r.y};
}

Mat2 rotation2x2(double angle) {
  double c = std::cos(angle), s = std::sin(angle);
  return Mat2::from_rows(c, -s, s, c);
}

// Closed form of Blinn ("Consider the lowly 2x2 matrix", 1996). Writing A as the sum of a
// rotation-like part (E, H) and a reflection-like part (F, G) gives both angles directly.
Svd2 svd2(const Mat2& a) {
  double e = 0.5 * (a(0, 0) + a(1, 1)), f = 0.5 * (a(0, 0) - a(1, 1));
  double g = 0.5 * (a(1, 0) + a(0, 1)), h = 0.5 * (a(1, 0) - a(0, 1));
  double q = std::sqrt(e * e + h * h), r = std::sqrt(f * f + g * g);
  double a1 = std::atan2(g, f), a2 = std::atan2(h, e);
  Svd2 s;
  s.s1 = q + r;
  s.s2 = q - r;
  s.theta = 0.5 * (a2 - a1);
  s.phi = 0.5 * (a2 + a1);
  return s;
}

Mat2 compose(const Svd2& s) {
  return rotation2x2(s.phi) * Mat2::from_rows(s.s1, 0, 0, s.s2) * rotation2x2(s.theta);
}

// ---------------------------------------------------------------------------------------- 3D

Mat4 translate(Vec3 t) {
  Mat4 m;
  m(0, 3) = t.x;
  m(1, 3) = t.y;
  m(2, 3) = t.z;
  return m;
}

Mat4 scale(Vec3 s) {
  Mat4 m;
  m(0, 0) = s.x;
  m(1, 1) = s.y;
  m(2, 2) = s.z;
  return m;
}

Mat4 rotate_x(double a) {
  double c = std::cos(a), s = std::sin(a);
  return Mat4::from_rows({1, 0, 0, 0}, {0, c, -s, 0}, {0, s, c, 0}, {0, 0, 0, 1});
}

Mat4 rotate_y(double a) {
  double c = std::cos(a), s = std::sin(a);
  return Mat4::from_rows({c, 0, s, 0}, {0, 1, 0, 0}, {-s, 0, c, 0}, {0, 0, 0, 1});
}

Mat4 rotate_z(double a) {
  double c = std::cos(a), s = std::sin(a);
  return Mat4::from_rows({c, -s, 0, 0}, {s, c, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1});
}

Mat4 rotate_axis(Vec3 axis, double angle) {
  Vec3 w = normalize(axis), u, v;
  orthonormal_basis(w, u, v);
  // B has rows u, v, w and takes the basis onto x, y, z.
  Mat4 b = Mat4::from_rows(Vec4(u, 0), Vec4(v, 0), Vec4(w, 0), {0, 0, 0, 1});
  return transpose(b) * rotate_z(angle) * b;
}

Mat4 rotate_rodrigues(Vec3 axis, double angle) {
  Vec3 a = normalize(axis);
  double c = std::cos(angle), s = std::sin(angle), k = 1.0 - c;
  return Mat4::from_rows({c + k * a.x * a.x, k * a.x * a.y - s * a.z, k * a.x * a.z + s * a.y, 0},
                         {k * a.y * a.x + s * a.z, c + k * a.y * a.y, k * a.y * a.z - s * a.x, 0},
                         {k * a.z * a.x - s * a.y, k * a.z * a.y + s * a.x, c + k * a.z * a.z, 0},
                         {0, 0, 0, 1});
}

Mat4 euler(double roll, double yaw, double pitch) {
  return rotate_z(roll) * rotate_y(yaw) * rotate_x(pitch);
}

Mat4 rotate_about_point(Vec3 axis, double angle, Vec3 c) {
  return translate(c) * rotate_axis(axis, angle) * translate(-c);
}

Mat4 frame_to_world(Vec3 u, Vec3 v, Vec3 w, Vec3 e) {
  return Mat4::from_rows({u.x, v.x, w.x, e.x}, {u.y, v.y, w.y, e.y}, {u.z, v.z, w.z, e.z},
                         {0, 0, 0, 1});
}

Mat4 world_to_frame(Vec3 u, Vec3 v, Vec3 w, Vec3 e) {
  Mat4 r = Mat4::from_rows(Vec4(u, 0), Vec4(v, 0), Vec4(w, 0), {0, 0, 0, 1});
  return r * translate(-e);
}

Mat4 look_at(Vec3 eye, Vec3 center, Vec3 up) {
  Vec3 forward = normalize(center - eye);  // -w
  Vec3 u = normalize(cross(forward, up));
  Vec3 v = cross(u, forward);
  return world_to_frame(u, v, -forward, eye);
}

Mat4 orthographic(double l, double r, double b, double t, double n, double f) {
  return Mat4::from_rows({2 / (r - l), 0, 0, -(r + l) / (r - l)},
                         {0, 2 / (t - b), 0, -(t + b) / (t - b)},
                         {0, 0, 2 / (n - f), -(n + f) / (n - f)}, {0, 0, 0, 1});
}

Mat4 projective(double n, double f) {
  return Mat4::from_rows({n, 0, 0, 0}, {0, n, 0, 0}, {0, 0, n + f, -f * n}, {0, 0, 1, 0});
}

Mat4 perspective(double l, double r, double b, double t, double n, double f) {
  Mat4 p = orthographic(l, r, b, t, n, f) * projective(n, f);
  for (double& x : p.m) x = -x;
  return p;
}

Mat4 perspective_fov(double fovy, double aspect, double n, double f) {
  double t = std::fabs(n) * std::tan(0.5 * fovy), r = t * aspect;
  return perspective(-r, r, -t, t, n, f);
}

Mat4 viewport(int width, int height) {
  double w = width, h = height;
  return Mat4::from_rows({w / 2, 0, 0, (w - 1) / 2}, {0, -h / 2, 0, (h - 1) / 2}, {0, 0, 1, 0},
                         {0, 0, 0, 1});
}

Mat3 normal_matrix(const Mat4& model_view) { return transpose(inverse(upper_left(model_view))); }

}  // namespace cg

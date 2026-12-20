// Curves (FCG chapter 15). The functions are templates over the
// point type, Vec2 or Vec3, which only needs P + P and P * double.
#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include "cg/math.h"

namespace cg {

// ------------------------------------------------------------------------------------- Bezier

// Bernstein polynomial B_{i,n}(t) = C(n, i) t^i (1 - t)^(n - i).
inline double bernstein(int n, int i, double t) {
  double c = 1;
  for (int k = 1; k <= i; ++k) c = c * (n - i + k) / k;
  return c * std::pow(t, i) * std::pow(1 - t, n - i);
}

// f(t) = sum_i B_{i,n}(t) P_i, with n + 1 control points.
template <class P>
P bezier(const std::vector<P>& pts, double t) {
  int n = int(pts.size()) - 1;
  P r = pts[0] * bernstein(n, 0, t);
  for (int i = 1; i <= n; ++i) r = r + pts[i] * bernstein(n, i, t);
  return r;
}

// de Casteljau's algorithm, repeated linear interpolation between consecutive points until one is
// left. When levels is given it receives every intermediate polygon, for drawing.
template <class P>
P de_casteljau(std::vector<P> pts, double t, std::vector<std::vector<P>>* levels = nullptr) {
  if (levels) levels->assign(1, pts);
  for (size_t k = pts.size() - 1; k > 0; --k) {
    for (size_t i = 0; i < k; ++i) pts[i] = lerp(pts[i], pts[i + 1], t);
    pts.resize(k);
    if (levels) levels->push_back(pts);
  }
  return pts[0];
}

// The two halves of the curve at t, whose control points are the first and the last points of the
// polygons that de Casteljau builds.
template <class P>
std::pair<std::vector<P>, std::vector<P>> bezier_split(const std::vector<P>& pts, double t) {
  std::vector<std::vector<P>> levels;
  de_casteljau(pts, t, &levels);
  std::vector<P> left, right;
  for (const auto& l : levels) {
    left.push_back(l.front());
    right.push_back(l.back());
  }
  return {left, std::vector<P>(right.rbegin(), right.rend())};
}

// Control points of the derivative (the hodograph), n (P_{i+1} - P_i), a Bezier curve of degree
// n - 1.
template <class P>
std::vector<P> bezier_derivative(const std::vector<P>& pts) {
  std::vector<P> d;
  int n = int(pts.size()) - 1;
  for (int i = 0; i < n; ++i) d.push_back((pts[i + 1] + pts[i] * -1.0) * double(n));
  return d;
}

template <class P>
P bezier_tangent(const std::vector<P>& pts, double t) {
  return de_casteljau(bezier_derivative(pts), t);
}

template <class P>
P bezier_second_derivative(const std::vector<P>& pts, double t) {
  if (pts.size() < 3) return pts[0] * 0.0;
  return de_casteljau(bezier_derivative(bezier_derivative(pts)), t);
}

// Signed curvature of a plane curve, k = (f' x f'') / |f'|^3. The cross product keeps the part of
// the acceleration that bends the path, and the cube of the speed removes the dependence on the
// parametrization.
inline double curvature(Vec2 d1, Vec2 d2) {
  double s = length(d1);
  return s > 0 ? cross(d1, d2) / (s * s * s) : 0.0;
}

struct OsculatingCircle {
  Vec2 center;
  double radius = 0, curvature = 0;
  bool finite = false;  // false where the curve is locally straight
};

// Circle of radius 1/|k| centered on the normal, on the side towards which the curve bends.
inline OsculatingCircle osculating_circle(const std::vector<Vec2>& pts, double t) {
  Vec2 p = de_casteljau(pts, t), d1 = bezier_tangent(pts, t), d2 = bezier_second_derivative(pts, t);
  OsculatingCircle c;
  c.curvature = curvature(d1, d2);
  if (std::fabs(c.curvature) < 1e-12 || length(d1) == 0) return c;
  c.radius = 1.0 / std::fabs(c.curvature);
  Vec2 n = normalize(perp(d1)) * (c.curvature > 0 ? 1.0 : -1.0);
  c.center = p + n * c.radius;
  c.finite = true;
  return c;
}

// Rational Bezier curve, sum w_i B_i P_i / sum w_i B_i. Evaluated as a polynomial Bezier curve of
// the homogeneous points (w_i P_i, w_i) followed by the division by the last coordinate.
template <class P>
P rational_bezier(const std::vector<P>& pts, const std::vector<double>& w, double t) {
  int n = int(pts.size()) - 1;
  P num = pts[0] * (w[0] * bernstein(n, 0, t));
  double den = w[0] * bernstein(n, 0, t);
  for (int i = 1; i <= n; ++i) {
    double b = w[i] * bernstein(n, i, t);
    num = num + pts[i] * b;
    den += b;
  }
  return num * (1.0 / den);
}

// A circular arc of angle theta < pi as a rational quadratic, with the middle control point at the
// intersection of the end tangents and weight cos(theta / 2). Polynomial curves cannot do this.
inline void circular_arc(Vec2 center, double radius, double a0, double a1, std::vector<Vec2>& pts,
                         std::vector<double>& w) {
  double half = 0.5 * (a1 - a0), mid = 0.5 * (a0 + a1);
  pts = {center + Vec2(std::cos(a0), std::sin(a0)) * radius,
         center + Vec2(std::cos(mid), std::sin(mid)) * (radius / std::cos(half)),
         center + Vec2(std::cos(a1), std::sin(a1)) * radius};
  w = {1.0, std::cos(half), 1.0};
}

// ------------------------------------------------------------------------- piecewise cubic paths

// A point of the path with its two handles in absolute coordinates. Between anchors i and i + 1
// there is a cubic with control points position_i, out_i, in_{i+1}, position_{i+1}.
struct Anchor {
  Vec2 position, in, out;
};

enum class Continuity { C0, C1, G1 };

inline std::vector<std::array<Vec2, 4>> path_segments(const std::vector<Anchor>& a) {
  std::vector<std::array<Vec2, 4>> s;
  for (size_t i = 0; i + 1 < a.size(); ++i) s.push_back({a[i].position, a[i].out, a[i + 1].in, a[i + 1].position});
  return s;
}

// After a handle of an anchor moves, rewrites the other handle of the same anchor. A segment leaves
// its first point towards p1 and reaches its last point from p2, so the two segments that share the
// anchor meet without a corner when both handles are collinear with it, on opposite sides. C1 makes
// the opposite handle the exact mirror (same tangent vector), G1 keeps its own length (same
// direction only), and C0 leaves it alone.
inline void enforce_continuity(Anchor& a, bool moved_out, Continuity mode) {
  if (mode == Continuity::C0) return;
  Vec2& moved = moved_out ? a.out : a.in;
  Vec2& other = moved_out ? a.in : a.out;
  Vec2 m = moved - a.position;
  double len_m = length(m);
  if (len_m == 0) return;
  double len = mode == Continuity::C1 ? len_m : length(other - a.position);
  other = a.position - m * (len / len_m);
}

// ------------------------------------------------------------------------ B-splines and NURBS

// Uniform knot vector for n control points and order k (degree k - 1). A clamped vector repeats the
// first and last knot k times, so the curve starts and ends at the end control points.
inline std::vector<double> uniform_knots(int n, int k, bool clamped) {
  std::vector<double> u(n + k);
  for (int i = 0; i < n + k; ++i) {
    if (!clamped)
      u[i] = i;
    else if (i < k)
      u[i] = 0;
    else if (i >= n)
      u[i] = n - k + 1;
    else
      u[i] = i - k + 1;
  }
  return u;
}

// Cox-de Boor recursion for the basis function N_{i,k}, of order k, with 0/0 taken as 0.
inline double bspline_basis(int i, int k, double t, const std::vector<double>& u) {
  if (k == 1) {
    // The last knot span is closed on the right so that t = u_max gives the end point.
    bool last = t == u.back() && u[i] < u[i + 1] && u[i + 1] == u.back();
    return (u[i] <= t && t < u[i + 1]) || last ? 1.0 : 0.0;
  }
  double a = 0, b = 0;
  if (u[i + k - 1] != u[i]) a = (t - u[i]) / (u[i + k - 1] - u[i]) * bspline_basis(i, k - 1, t, u);
  if (u[i + k] != u[i + 1]) b = (u[i + k] - t) / (u[i + k] - u[i + 1]) * bspline_basis(i + 1, k - 1, t, u);
  return a + b;
}

// Valid parameter range [u_{k-1}, u_n], where the basis functions add up to 1.
inline std::pair<double, double> bspline_domain(int n, int k, const std::vector<double>& u) {
  return {u[k - 1], u[n]};
}

template <class P>
P bspline(const std::vector<P>& pts, int k, const std::vector<double>& u, double t) {
  P r = pts[0] * 0.0;
  for (size_t i = 0; i < pts.size(); ++i) r = r + pts[i] * bspline_basis(int(i), k, t, u);
  return r;
}

// NURBS, the B-spline with a weight per control point and the same normalization as the rational
// Bezier curve.
template <class P>
P nurbs(const std::vector<P>& pts, const std::vector<double>& w, int k, const std::vector<double>& u, double t) {
  P num = pts[0] * 0.0;
  double den = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    double b = w[i] * bspline_basis(int(i), k, t, u);
    num = num + pts[i] * b;
    den += b;
  }
  return num * (1.0 / den);
}

// Exact circle as a quadratic NURBS with nine control points on a square, weights 1 at the corners
// of the circle and sqrt(2)/2 at the corners of the square, and knots at quarter turns.
struct NurbsCurve {
  std::vector<Vec2> points;
  std::vector<double> weights, knots;
  int order = 3;
};
inline NurbsCurve nurbs_circle(Vec2 c, double r) {
  NurbsCurve n;
  const double s = std::sqrt(0.5);
  const double xy[9][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}, {1, 0}};
  for (int i = 0; i < 9; ++i) {
    n.points.push_back(c + Vec2(xy[i][0], xy[i][1]) * r);
    n.weights.push_back(i % 2 ? s : 1.0);
  }
  n.knots = {0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1};
  return n;
}

// ----------------------------------------------------------------------------- Catmull-Rom

// Interpolating cubic between p1 and p2 whose tangents there are (p2 - p0) / 2 and (p3 - p1) / 2,
// so a chain of these segments passes through every point with a continuous tangent. Written in
// Bezier form, with inner control points p1 + (p2 - p0) / 6 and p2 - (p3 - p1) / 6.
template <class P>
std::vector<P> catmull_rom_to_bezier(const P& p0, const P& p1, const P& p2, const P& p3) {
  return {p1, p1 + (p2 + p0 * -1.0) * (1.0 / 6.0), p2 + (p3 + p1 * -1.0) * (-1.0 / 6.0), p2};
}

template <class P>
P catmull_rom(const P& p0, const P& p1, const P& p2, const P& p3, double t) {
  return de_casteljau(catmull_rom_to_bezier(p0, p1, p2, p3), t);
}

// Samples a Catmull-Rom spline through all the points, repeating the end points as neighbors.
template <class P>
std::vector<P> catmull_rom_chain(const std::vector<P>& pts, int samples_per_segment) {
  std::vector<P> out;
  int n = int(pts.size());
  for (int i = 0; i + 1 < n; ++i) {
    const P& p0 = pts[std::max(i - 1, 0)];
    const P& p3 = pts[std::min(i + 2, n - 1)];
    for (int s = 0; s < samples_per_segment; ++s)
      out.push_back(catmull_rom(p0, pts[i], pts[i + 1], p3, double(s) / samples_per_segment));
  }
  out.push_back(pts.back());
  return out;
}

// ---------------------------------------------------- basis matrices (FCG 15.3, 15.5 and 15.6)

// A cubic piece in matrix form, f(u) = u B p with u = (1, u, u^2, u^3), the basis matrix B and the
// four control values p, points or derivatives. B is the inverse of the constraint matrix C, whose
// row i writes p_i in terms of the canonical coefficients, p = C a, so that a = B p. The blending
// functions are b(u) = u B, and f(u) = sum_i b_i(u) p_i.
//
// Hermite, p = (f(0), f'(0), f(1), f'(1)).
inline Mat4 hermite_basis() {
  return Mat4::from_rows({1, 0, 0, 0}, {0, 1, 0, 0}, {-3, -2, 3, -1}, {2, 1, -2, 1});
}
// One segment of a natural cubic chain, p = (f(0), f'(0), f''(0), f(1)).
inline Mat4 natural_basis() {
  return Mat4::from_rows({1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0.5, 0}, {-1, -1, -0.5, 1});
}
// Cardinal, p = four consecutive points. The segment goes from p1 to p2 with f'(0) = s (p2 - p0)
// and f'(1) = s (p3 - p1), s = (1 - tension) / 2, and tension 0 gives Catmull-Rom.
inline Mat4 cardinal_basis(double tension) {
  double s = (1 - tension) / 2;
  return Mat4::from_rows({0, 1, 0, 0}, {-s, 0, s, 0}, {2 * s, s - 3, 3 - 2 * s, -s}, {-s, 2 - s, s - 2, s});
}
// Cubic Bezier, p = the four control points.
inline Mat4 bezier_basis() {
  return Mat4::from_rows({1, 0, 0, 0}, {-3, 3, 0, 0}, {3, -6, 3, 0}, {-1, 3, -3, 1});
}
// Uniform cubic B-spline, p = four consecutive control points. The book prints it with the rows in
// the order u^3, u^2, u, 1, and here they follow the order of the other matrices.
inline Mat4 uniform_bspline_basis() {
  Mat4 b = Mat4::from_rows({1, 4, 1, 0}, {-3, 0, 3, 0}, {3, -6, 3, 0}, {-1, 3, -3, 1});
  for (double& x : b.m) x /= 6;
  return b;
}

inline std::array<double, 4> blending(const Mat4& b, double u) {
  std::array<double, 4> w{};
  double pw[4] = {1, u, u * u, u * u * u};
  for (int j = 0; j < 4; ++j)
    for (int i = 0; i < 4; ++i) w[size_t(j)] += pw[i] * b(i, j);
  return w;
}

template <class P>
P cubic(const Mat4& b, const std::array<P, 4>& p, double u) {
  std::array<double, 4> w = blending(b, u);
  return p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3];
}

// Cardinal spline through pts (FCG 15.5.3). With n points it has n - 3 segments and interpolates
// every point but the first and the last, which only give the end tangents.
template <class P>
std::vector<P> cardinal_chain(const std::vector<P>& pts, double tension, int samples_per_segment) {
  std::vector<P> out;
  Mat4 b = cardinal_basis(tension);
  for (size_t i = 0; i + 3 < pts.size(); ++i)
    for (int s = 0; s < samples_per_segment; ++s)
      out.push_back(cubic<P>(b, {pts[i], pts[i + 1], pts[i + 2], pts[i + 3]}, double(s) / samples_per_segment));
  if (pts.size() >= 4) out.push_back(pts[pts.size() - 2]);
  return out;
}

// Hermite spline (FCG 15.5.2), one segment between each pair of consecutive points with the given
// derivatives there, so the curve is C1.
template <class P>
std::vector<P> hermite_chain(const std::vector<P>& pts, const std::vector<P>& derivatives, int samples_per_segment) {
  std::vector<P> out;
  Mat4 b = hermite_basis();
  for (size_t i = 0; i + 1 < pts.size(); ++i)
    for (int s = 0; s < samples_per_segment; ++s)
      out.push_back(
          cubic<P>(b, {pts[i], derivatives[i], pts[i + 1], derivatives[i + 1]}, double(s) / samples_per_segment));
  out.push_back(pts.back());
  return out;
}

// Natural cubic chain (FCG 15.5.1). The first segment takes the derivative d0 and the second
// derivative dd0 given at the first point, and every later one copies the position and the first
// and second derivatives at the end of the previous segment, so the curve is C2 and interpolates,
// but a change at the start moves everything after it.
template <class P>
std::vector<P> natural_chain(const std::vector<P>& pts, P d0, P dd0, int samples_per_segment) {
  std::vector<P> out;
  Mat4 b = natural_basis();
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    std::array<P, 4> p = {pts[i], d0, dd0, pts[i + 1]};
    for (int s = 0; s < samples_per_segment; ++s) out.push_back(cubic(b, p, double(s) / samples_per_segment));
    // a = B p, and f'(1) = a1 + 2 a2 + 3 a3, f''(1) = 2 a2 + 6 a3.
    P a[4];
    for (int r = 0; r < 4; ++r) a[r] = p[0] * b(r, 0) + p[1] * b(r, 1) + p[2] * b(r, 2) + p[3] * b(r, 3);
    d0 = a[1] + a[2] * 2.0 + a[3] * 3.0;
    dd0 = a[2] * 2.0 + a[3] * 6.0;
  }
  out.push_back(pts.back());
  return out;
}

// Lagrange form of the interpolating polynomial (FCG 15.3.6), b_i(x) = prod_{j != i} (x - t_j) / (t_i - t_j),
// and the curve sum_i b_i(x) p_i, which passes through p_i at t_i.
inline double lagrange_basis(int i, const std::vector<double>& t, double x) {
  double b = 1;
  for (size_t j = 0; j < t.size(); ++j)
    if (int(j) != i) b *= (x - t[j]) / (t[size_t(i)] - t[j]);
  return b;
}

template <class P>
P lagrange(const std::vector<P>& pts, const std::vector<double>& t, double x) {
  P f = pts[0] * lagrange_basis(0, t, x);
  for (size_t i = 1; i < pts.size(); ++i) f = f + pts[i] * lagrange_basis(int(i), t, x);
  return f;
}

// ------------------------------------------------------------------------ reparametrization

// Arc length reparametrization. The curve is sampled into a polyline, and the parameter t that has
// travelled a given fraction of the total length is found by binary search and linear
// interpolation, so that equal steps in s give equal distances along the curve.
template <class P>
class ArcLength {
 public:
  template <class F>
  ArcLength(F&& curve, int samples) {
    P prev = curve(0.0);
    t_.push_back(0);
    s_.push_back(0);
    for (int i = 1; i <= samples; ++i) {
      double t = double(i) / samples;
      P p = curve(t);
      s_.push_back(s_.back() + length(p + prev * -1.0));
      t_.push_back(t);
      prev = p;
    }
  }
  double total() const { return s_.back(); }
  // Parameter at the fraction s in [0, 1] of the length.
  double parameter(double s) const {
    double target = clamp(s, 0, 1) * total();
    size_t hi = std::lower_bound(s_.begin(), s_.end(), target) - s_.begin();
    if (hi == 0) return 0;
    if (hi >= s_.size()) return 1;
    double f = (target - s_[hi - 1]) / (s_[hi] - s_[hi - 1]);
    return lerp(t_[hi - 1], t_[hi], f);
  }

 private:
  std::vector<double> t_, s_;
};

}  // namespace cg

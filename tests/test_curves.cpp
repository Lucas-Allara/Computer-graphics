// Curves.
#include <random>

#include "cg/curves.h"
#include "cg/transform.h"
#include "check.h"

using namespace cg;

static std::mt19937 rng(5);
static double rnd(double a = -1, double b = 1) { return std::uniform_real_distribution<double>(a, b)(rng); }
static std::vector<Vec2> polygon(int n) {
  std::vector<Vec2> p;
  for (int i = 0; i < n; ++i) p.push_back({rnd(), rnd()});
  return p;
}

static void bezier_evaluation() {
  for (int degree = 1; degree <= 7; ++degree) {
    auto p = polygon(degree + 1);
    for (int k = 0; k < 10; ++k) {
      double t = rnd(0, 1);
      Vec2 a = bezier(p, t), b = de_casteljau(p, t);
      CHECK_CLOSE(a, b, 1e-13);
      // Convex hull property: the curve stays in the bounding box of the control points.
      double lo = 1e9, hi = -1e9;
      for (Vec2 q : p) lo = std::min(lo, q.x), hi = std::max(hi, q.x);
      CHECK(b.x >= lo - 1e-12 && b.x <= hi + 1e-12);
    }
    CHECK_CLOSE(de_casteljau(p, 0), p.front(), 1e-15);
    CHECK_CLOSE(de_casteljau(p, 1), p.back(), 1e-15);
    double sum = 0;
    for (int i = 0; i <= degree; ++i) sum += bernstein(degree, i, 0.3);
    CHECK_NEAR(sum, 1, 1e-14);  // partition of unity
  }
}

static void book_exercise() {
  // FCG 15, exercise 8. de Casteljau on (0, 0), (0, 1), (1, 1), (1, 0) gives (0.5, 0.75) at u = 0.5
  // and (0.84375, 0.5625) at u = 0.75.
  std::vector<Vec2> c = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
  CHECK_CLOSE(de_casteljau(c, 0.5), Vec2(0.5, 0.75), 1e-15);
  CHECK_CLOSE(de_casteljau(c, 0.75), Vec2(0.84375, 0.5625), 1e-15);
}

static void subdivision_and_derivatives() {
  auto p = polygon(4);
  double t = 0.35;
  auto [left, right] = bezier_split(p, t);
  for (double s : {0.0, 0.2, 0.7, 1.0}) {
    CHECK_CLOSE(de_casteljau(left, s), de_casteljau(p, t * s), 1e-13);
    CHECK_CLOSE(de_casteljau(right, s), de_casteljau(p, t + (1 - t) * s), 1e-13);
  }
  double h = 1e-6;
  for (double s : {0.1, 0.5, 0.9}) {
    Vec2 fd = (de_casteljau(p, s + h) - de_casteljau(p, s - h)) / (2 * h);
    CHECK_CLOSE(bezier_tangent(p, s), fd, 1e-7);
    Vec2 fd2 = (bezier_tangent(p, s + h) - bezier_tangent(p, s - h)) / (2 * h);
    CHECK_CLOSE(bezier_second_derivative(p, s), fd2, 1e-6);
  }
  // At its ends a cubic leaves towards p1 and arrives from p2, with three times those vectors.
  CHECK_CLOSE(bezier_tangent(p, 0), (p[1] - p[0]) * 3.0, 1e-13);
  CHECK_CLOSE(bezier_tangent(p, 1), (p[3] - p[2]) * 3.0, 1e-13);
}

static void curvature_and_osculating_circle() {
  // The quadratic with control points (-1, 1), (0, -1), (1, 1) is the parabola y = x^2, whose
  // curvature at the vertex is 2, so the osculating circle there has radius 1/2 and center (0, 1/2).
  std::vector<Vec2> p = {{-1, 1}, {0, -1}, {1, 1}};
  OsculatingCircle c = osculating_circle(p, 0.5);
  CHECK(c.finite);
  CHECK_NEAR(c.curvature, 2, 1e-12);
  CHECK_CLOSE(c.center, Vec2(0, 0.5), 1e-12);
  // A straight segment has zero curvature and no finite circle.
  std::vector<Vec2> line = {{0, 0}, {1, 1}, {2, 2}, {3, 3}};
  CHECK(!osculating_circle(line, 0.4).finite);
  // Curvature does not depend on the parametrization, only on the shape. Reversing the control
  // points flips the sign, since the curve turns the other way.
  auto q = polygon(4);
  std::vector<Vec2> rev(q.rbegin(), q.rend());
  CHECK_NEAR(osculating_circle(q, 0.3).curvature, -osculating_circle(rev, 0.7).curvature, 1e-9);
}

static void rational_curves() {
  std::vector<Vec2> pts;
  std::vector<double> w;
  circular_arc({1, 2}, 1.5, 0.2, 2.0, pts, w);
  double worst = 0;
  for (int i = 0; i <= 100; ++i) worst = std::max(worst, std::fabs(length(rational_bezier(pts, w, i / 100.0) - Vec2(1, 2)) - 1.5));
  CHECK(worst < 1e-12);
  // The same control points without weights (a polynomial curve) miss the circle.
  double poly = 0;
  for (int i = 0; i <= 100; ++i) poly = std::max(poly, std::fabs(length(bezier(pts, i / 100.0) - Vec2(1, 2)) - 1.5));
  CHECK(poly > 1e-2);
  // With equal weights a rational curve is the polynomial one.
  auto p = polygon(4);
  CHECK_CLOSE(rational_bezier(p, {2, 2, 2, 2}, 0.4), bezier(p, 0.4), 1e-14);
  // Raising the weight of a control point pulls the curve towards it.
  double d1 = length(rational_bezier(p, {1, 1, 1, 1}, 0.4) - p[1]);
  double d2 = length(rational_bezier(p, {1, 4, 1, 1}, 0.4) - p[1]);
  CHECK(d2 < d1);
  // NURBS circle.
  NurbsCurve n = nurbs_circle({-1, 0.5}, 2);
  worst = 0;
  for (int i = 0; i <= 400; ++i)
    worst = std::max(worst, std::fabs(length(nurbs(n.points, n.weights, n.order, n.knots, i / 400.0) - Vec2(-1, 0.5)) - 2));
  CHECK(worst < 1e-12);
}

static void bsplines() {
  int n = 7, k = 4;
  for (bool clamped : {false, true}) {
    auto u = uniform_knots(n, k, clamped);
    auto [a, b] = bspline_domain(n, k, u);
    for (int s = 0; s <= 50; ++s) {
      double t = a + (b - a) * s / 50.0, sum = 0;
      bool positive = true;
      for (int i = 0; i < n; ++i) {
        double v = bspline_basis(i, k, t, u);
        sum += v;
        positive &= v >= 0;
      }
      CHECK_NEAR(sum, 1, 1e-12);
      CHECK(positive);
    }
  }
  // A clamped curve starts and ends at its end control points.
  auto p = polygon(n);
  auto u = uniform_knots(n, k, true);
  auto [a, b] = bspline_domain(n, k, u);
  CHECK_CLOSE(bspline(p, k, u, a), p.front(), 1e-12);
  CHECK_CLOSE(bspline(p, k, u, b), p.back(), 1e-12);
  // A cubic B-spline (order 4) is C2 at its knots, order - 2 = 2.
  auto uu = uniform_knots(n, k, false);
  double h = 1e-4;
  for (int knot = k; knot < n; ++knot) {
    double t = uu[knot];
    auto f = [&](double s) { return bspline(p, k, uu, s); };
    Vec2 d2_left = (f(t) - f(t - h) * 2.0 + f(t - 2 * h)) / (h * h);
    Vec2 d2_right = (f(t + 2 * h) - f(t + h) * 2.0 + f(t)) / (h * h);
    CHECK_CLOSE(d2_left, d2_right, 1e-2);
  }
  // FCG 15.6.2. On the uniform knots 0, 1, 2, ..., the cubic basis at t = 3 + u is
  // (1/6) ((1 - u)^3, 3u^3 - 6u^2 + 4, -3u^3 + 3u^2 + 3u + 1, u^3), which is (1/6) (1, 4, 1, 0) at
  // u = 0.
  std::vector<double> knots = {0, 1, 2, 3, 4, 5, 6, 7};
  for (double s : {0.0, 0.25, 0.5, 0.9}) {
    double w[4] = {std::pow(1 - s, 3) / 6, (3 * s * s * s - 6 * s * s + 4) / 6,
                   (-3 * s * s * s + 3 * s * s + 3 * s + 1) / 6, s * s * s / 6};
    for (int i = 0; i < 4; ++i) CHECK_NEAR(bspline_basis(i, 4, 3 + s, knots), w[i], 1e-14);
  }
  // FCG 15.6.3. With the knots 0, 0, 0, 1, 2, ... of the quadratic that interpolates its first
  // point, the first two functions on [0, 1] are (1 - t)^2 and 2t - 1.5t^2.
  std::vector<double> kq = {0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6};
  for (double s : {0.0, 0.3, 0.8}) {
    CHECK_NEAR(bspline_basis(0, 3, s, kq), (1 - s) * (1 - s), 1e-14);
    CHECK_NEAR(bspline_basis(1, 3, s, kq), 2 * s - 1.5 * s * s, 1e-14);
  }
}

static void affine_invariance() {
  Mat3 m = translate2({0.3, -2}) * rotate2(0.8) * shear2(0.5, 0) * scale2({2, 0.7});
  auto p = polygon(6);
  std::vector<Vec2> q;
  for (Vec2 x : p) q.push_back(transform_point2(m, x));
  std::vector<double> w = {1, 2, 0.5, 1, 3, 1};
  auto u = uniform_knots(6, 3, true);
  for (double t : {0.1, 0.45, 0.8}) {
    CHECK_CLOSE(de_casteljau(q, t), transform_point2(m, de_casteljau(p, t)), 1e-12);
    CHECK_CLOSE(bspline(q, 3, u, 4 * t), transform_point2(m, bspline(p, 3, u, 4 * t)), 1e-12);
    CHECK_CLOSE(rational_bezier(q, w, t), transform_point2(m, rational_bezier(p, w, t)), 1e-12);
  }
}

static void continuity() {
  for (Continuity mode : {Continuity::C1, Continuity::G1}) {
    std::vector<Anchor> a = {{{0, 0}, {-1, 0}, {1, 1}}, {{3, 0}, {2, 1}, {4, -0.5}}, {{6, 1}, {5, 1}, {7, 1}}};
    a[1].out = {5, -2};  // the user drags the outgoing handle
    double before = length(a[1].in - a[1].position);
    enforce_continuity(a[1], true, mode);
    auto seg = path_segments(a);
    Vec2 t0 = bezier_tangent(std::vector<Vec2>(seg[0].begin(), seg[0].end()), 1.0);
    Vec2 t1 = bezier_tangent(std::vector<Vec2>(seg[1].begin(), seg[1].end()), 0.0);
    CHECK_NEAR(cross(t0, t1), 0, 1e-12);  // same direction
    CHECK(dot(t0, t1) > 0);
    if (mode == Continuity::C1)
      CHECK_CLOSE(t0, t1, 1e-12);  // same vector
    else
      CHECK_NEAR(length(a[1].in - a[1].position), before, 1e-12);  // the other handle kept its length
  }
}

static void catmull_rom_and_arc_length() {
  auto p = polygon(6);
  auto chain = catmull_rom_chain(p, 10);
  for (size_t i = 0; i < p.size(); ++i) CHECK_CLOSE(chain[std::min(i * 10, chain.size() - 1)], p[i], 1e-13);
  // The tangent at an inner point is the same from both segments.
  auto left = catmull_rom_to_bezier(p[0], p[1], p[2], p[3]), right = catmull_rom_to_bezier(p[1], p[2], p[3], p[4]);
  CHECK_CLOSE(bezier_tangent(left, 1.0), bezier_tangent(right, 0.0), 1e-13);
  CHECK_CLOSE(bezier_tangent(left, 1.0), (p[3] - p[1]) * 0.5, 1e-13);  // (p3 - p1) / 2

  std::vector<Vec2> c = {{0, 0}, {0.1, 1}, {2, 1}, {2, 0}};
  ArcLength<Vec2> al([&](double t) { return de_casteljau(c, t); }, 4000);
  double step = al.total() / 10, worst = 0;
  Vec2 prev = de_casteljau(c, al.parameter(0));
  for (int i = 1; i <= 10; ++i) {
    Vec2 q = de_casteljau(c, al.parameter(i / 10.0));
    // Chords are a bit shorter than the arcs they span.
    worst = std::max(worst, std::fabs(length(q - prev) - step) / step);
    prev = q;
  }
  CHECK(worst < 0.01);
}

static void basis_matrices() {
  // FCG 15.3.3, the basis matrix is the inverse of the constraint matrix. A quadratic by its points
  // at u = 0, 0.5 and 1, and one by its value and two derivatives at u = 0.5.
  CHECK_CLOSE(inverse(Mat3::from_rows({1, 0, 0}, {1, 0.5, 0.25}, {1, 1, 1})),
              Mat3::from_rows({1, 0, 0}, {-3, 4, -1}, {2, -4, 2}), 1e-12);
  CHECK_CLOSE(inverse(Mat3::from_rows({1, 0.5, 0.25}, {0, 1, 1}, {0, 0, 2})),
              Mat3::from_rows({1, -0.5, 0.125}, {0, 1, -0.5}, {0, 0, 0.5}), 1e-12);
  // The cubics of 15.3.4, 15.5.1 and 15.6.1 from their constraints. A Bezier curve has p1 = f(0) +
  // f'(0) / 3 and p2 = f(1) - f'(1) / 3.
  CHECK_CLOSE(inverse(Mat4::from_rows({1, 0, 0, 0}, {0, 1, 0, 0}, {1, 1, 1, 1}, {0, 1, 2, 3})), hermite_basis(), 1e-12);
  CHECK_CLOSE(inverse(Mat4::from_rows({1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 2, 0}, {1, 1, 1, 1})), natural_basis(), 1e-12);
  CHECK_CLOSE(inverse(Mat4::from_rows({1, 0, 0, 0}, {1, 1.0 / 3, 0, 0}, {1, 2.0 / 3, 1.0 / 3, 0}, {1, 1, 1, 1})),
              bezier_basis(), 1e-12);

  // Each matrix form agrees with the direct construction. Bezier with de Casteljau, the uniform
  // B-spline with Cox-de Boor and cardinal with tension 0 with Catmull-Rom.
  std::array<Vec2, 4> p = {Vec2(0, 0), Vec2(0.3, 1.2), Vec2(1.4, 0.9), Vec2(2, -0.2)};
  std::vector<Vec2> pv(p.begin(), p.end());
  std::vector<double> knots = {0, 1, 2, 3, 4, 5, 6, 7};
  for (double u : {0.0, 0.2, 0.5, 0.85, 1.0}) {
    CHECK_CLOSE(cubic(bezier_basis(), p, u), de_casteljau(pv, u), 1e-14);
    CHECK_CLOSE(cubic(cardinal_basis(0), p, u), catmull_rom(p[0], p[1], p[2], p[3], u), 1e-14);
    if (u < 1) CHECK_CLOSE(cubic(uniform_bspline_basis(), p, u), bspline(pv, 4, knots, 3 + u), 1e-14);
    // The blending functions of the approximating and cardinal forms add up to 1, so the curves
    // are affine combinations of their points.
    for (const Mat4& b : {bezier_basis(), uniform_bspline_basis(), cardinal_basis(0.4)}) {
      auto w = blending(b, u);
      CHECK_NEAR(w[0] + w[1] + w[2] + w[3], 1, 1e-14);
    }
  }
  // FCG 15.5.3. A cardinal segment goes from p1 to p2 with derivatives (1 - t) / 2 (p2 - p0) and
  // (1 - t) / 2 (p3 - p1).
  double tension = 0.4, s = (1 - tension) / 2, h = 1e-6;
  auto f = [&](double u) { return cubic(cardinal_basis(tension), p, u); };
  CHECK_CLOSE(f(0), p[1], 1e-15);
  CHECK_CLOSE(f(1), p[2], 1e-15);
  CHECK_CLOSE((f(h) - f(0)) / h, (p[2] - p[0]) * s, 1e-5);
  CHECK_CLOSE((f(1) - f(1 - h)) / h, (p[3] - p[1]) * s, 1e-5);
}

static void interpolating_splines() {
  // Hermite (FCG 15.5.2). The chain passes through the points with the given derivatives.
  std::vector<Vec2> pts = {{0, 0}, {1, 1}, {2, -0.5}, {3, 0.4}}, der = {{1, 2}, {1, 0}, {0.5, -1}, {1, 1}};
  const int n = 50;
  std::vector<Vec2> hc = hermite_chain(pts, der, n);
  for (size_t i = 0; i < pts.size(); ++i) CHECK_CLOSE(hc[i * n], pts[i], 1e-14);
  Vec2 d1 = cubic(hermite_basis(), std::array<Vec2, 4>{pts[1], der[1], pts[2], der[2]}, 1e-7) - pts[1];
  CHECK_CLOSE(d1 * 1e7, der[1], 1e-5);

  // Natural cubic chain (FCG 15.5.1). It passes through the points and is C2 at the joints.
  std::vector<Vec2> nc = natural_chain(pts, Vec2(1, 0), Vec2(0, 0), n);
  for (size_t i = 0; i < pts.size(); ++i) CHECK_CLOSE(nc[i * n], pts[i], 1e-12);
  // One-sided differences on both sides of each joint, fine enough that their error, of the order
  // of the step times the third derivative, which jumps at the joint, stays small.
  const int fine = 2000;
  std::vector<Vec2> nf = natural_chain(pts, Vec2(1, 0), Vec2(0, 0), fine);
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    size_t k = i * fine;
    double f2 = double(fine) * fine;
    Vec2 left = (nf[k] - nf[k - 1] * 2.0 + nf[k - 2]) * f2, right = (nf[k + 2] - nf[k + 1] * 2.0 + nf[k]) * f2;
    Vec2 slope_left = (nf[k] - nf[k - 1]) * double(fine), slope_right = (nf[k + 1] - nf[k]) * double(fine);
    CHECK(length(left - right) < 0.01 * std::max(1.0, length(left)));
    CHECK(length(slope_left - slope_right) < 0.03 * std::max(1.0, length(slope_left)));
  }

  // Lagrange (FCG 15.3.6). The basis is 1 at its own node and 0 at the others, adds up to 1, and
  // the polynomial through four points is the cubic whose constraint matrix has rows (1, t, t^2, t^3).
  std::vector<double> t = {0, 0.4, 0.7, 1};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) CHECK_NEAR(lagrange_basis(i, t, t[size_t(j)]), i == j ? 1 : 0, 1e-14);
  Mat4 c;
  for (int r = 0; r < 4; ++r)
    for (int k = 0; k < 4; ++k) c(r, k) = std::pow(t[size_t(r)], k);
  std::array<Vec2, 4> q = {pts[0], pts[1], pts[2], pts[3]};
  for (double x : {0.1, 0.55, 0.9}) {
    CHECK_NEAR(lagrange_basis(0, t, x) + lagrange_basis(1, t, x) + lagrange_basis(2, t, x) + lagrange_basis(3, t, x),
               1, 1e-14);
    CHECK_CLOSE(lagrange(pts, t, x), cubic(inverse(c), q, x), 1e-12);
  }
}

int main() {
  bezier_evaluation();
  book_exercise();
  subdivision_and_derivatives();
  curvature_and_osculating_circle();
  rational_curves();
  bsplines();
  affine_invariance();
  continuity();
  catmull_rom_and_arc_length();
  basis_matrices();
  interpolating_splines();
  return check::summary("curves");
}

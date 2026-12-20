#include "cg/implicit.h"

namespace cg {

double sd_sphere(Vec3 p, double r) { return length(p) - r; }

double sd_box(Vec3 p, Vec3 h) {
  Vec3 q = abs(p) - h;
  return length(max(q, Vec3(0.0))) + std::min(max_component(q), 0.0);
}

double sd_round_box(Vec3 p, Vec3 h, double r) { return sd_box(p, h - Vec3(r)) - r; }

double sd_torus(Vec3 p, double R, double r) {
  Vec2 q(std::sqrt(p.x * p.x + p.z * p.z) - R, p.y);
  return length(q) - r;
}

double sd_cylinder(Vec3 p, double r, double h) {
  Vec2 d(std::sqrt(p.x * p.x + p.z * p.z) - r, std::fabs(p.y) - h);
  Vec2 dp(std::max(d.x, 0.0), std::max(d.y, 0.0));
  return std::min(std::max(d.x, d.y), 0.0) + length(dp);
}

double sd_capsule(Vec3 p, Vec3 a, Vec3 b, double r) {
  Vec3 pa = p - a, ba = b - a;
  double h = clamp(dot(pa, ba) / dot(ba, ba), 0, 1);
  return length(pa - ba * h) - r;
}

double sd_plane(Vec3 p, Vec3 n, double offset) { return dot(p, n) + offset; }

double smooth_union(double a, double b, double k) {
  double h = std::max(k - std::fabs(a - b), 0.0) / k;
  return std::min(a, b) - h * h * k * 0.25;
}

double smooth_intersection(double a, double b, double k) { return -smooth_union(-a, -b, k); }

double smooth_subtraction(double a, double b, double k) { return smooth_intersection(a, -b, k); }

double rfunction_union(double f, double g, double alpha) {
  return (f + g - std::sqrt(std::max(0.0, f * f + g * g - 2 * alpha * f * g))) / (1 + alpha);
}

double rfunction_intersection(double f, double g, double alpha) {
  return (f + g + std::sqrt(std::max(0.0, f * f + g * g - 2 * alpha * f * g))) / (1 + alpha);
}

double kernel(Kernel k, double r, double R) {
  double s = r / R;
  switch (k) {
    case Kernel::Blinn:
      // a chosen so that the kernel is 1 % of its peak at r = R.
      return std::exp(-std::log(100.0) * s * s);
    case Kernel::Metaball:
      if (s <= 1.0 / 3.0) return 1 - 3 * s * s;
      if (s <= 1.0) return 1.5 * (1 - s) * (1 - s);
      return 0;
    case Kernel::SoftObject: {
      if (s >= 1) return 0;
      double s2 = s * s, s4 = s2 * s2;
      return 1 - (4.0 / 9.0) * s4 * s2 + (17.0 / 9.0) * s4 - (22.0 / 9.0) * s2;
    }
    case Kernel::Wyvill: {
      if (s >= 1) return 0;
      double q = 1 - s * s;
      return q * q * q;
    }
  }
  return 0;
}

double blob_field(Vec3 p, const std::vector<Blob>& blobs, Kernel k) {
  double s = 0;
  for (const Blob& b : blobs) s += kernel(k, length(p - b.center), b.radius);
  return s;
}

Vec3 twist(Vec3 p, double k) {
  double c = std::cos(k * p.y), s = std::sin(k * p.y);
  return {c * p.x - s * p.z, p.y, s * p.x + c * p.z};
}

Vec3 bend(Vec3 p, double k) {
  double c = std::cos(k * p.x), s = std::sin(k * p.x);
  return {c * p.x - s * p.y, s * p.x + c * p.y, p.z};
}

Vec3 gradient(const Field& f, Vec3 p, double h) {
  return Vec3(f(p + Vec3(h, 0, 0)) - f(p - Vec3(h, 0, 0)), f(p + Vec3(0, h, 0)) - f(p - Vec3(0, h, 0)),
              f(p + Vec3(0, 0, h)) - f(p - Vec3(0, 0, h))) /
         (2 * h);
}

Vec3 field_normal(const Field& f, Vec3 p, double h) { return normalize(gradient(f, p, h)); }

double CsgNode::eval(Vec3 p) const {
  switch (op) {
    case Op::Leaf: return leaf(p);
    case Op::Union: return op_union(a->eval(p), b->eval(p));
    case Op::Intersection: return op_intersection(a->eval(p), b->eval(p));
    case Op::Subtraction: return op_subtraction(a->eval(p), b->eval(p));
    case Op::SmoothUnion: return smooth_union(a->eval(p), b->eval(p), k);
  }
  return 0;
}

std::shared_ptr<CsgNode> csg_leaf(Field f) {
  auto n = std::make_shared<CsgNode>();
  n->leaf = std::move(f);
  return n;
}

std::shared_ptr<CsgNode> csg(CsgNode::Op op, std::shared_ptr<CsgNode> a, std::shared_ptr<CsgNode> b, double k) {
  auto n = std::make_shared<CsgNode>();
  n->op = op;
  n->a = std::move(a);
  n->b = std::move(b);
  n->k = k;
  return n;
}

Grid sample_grid(const Field& f, Vec3 min, Vec3 max, int n) {
  Grid g;
  g.min = min;
  g.max = max;
  g.n = n;
  g.values.resize(size_t(n + 1) * (n + 1) * (n + 1));
#pragma omp parallel for collapse(2) schedule(static)
  for (int k = 0; k <= n; ++k)
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i) g.values[g.index(i, j, k)] = f(g.point(i, j, k));
  return g;
}

}  // namespace cg

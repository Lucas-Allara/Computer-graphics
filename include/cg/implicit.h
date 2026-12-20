// Implicit surfaces. A surface is the set where a scalar field takes a
// given value. For signed distance functions (SDF) the field is the distance to the surface,
// negative inside, and the surface is the zero set.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "cg/math.h"

namespace cg {

using Field = std::function<double(Vec3)>;

// Signed distance functions of primitives (Quilez, "distance functions").
double sd_sphere(Vec3 p, double r);
double sd_box(Vec3 p, Vec3 half_size);
double sd_round_box(Vec3 p, Vec3 half_size, double radius);
double sd_torus(Vec3 p, double major_radius, double minor_radius);  // around the y axis
double sd_cylinder(Vec3 p, double radius, double half_height);      // capped, along y
double sd_capsule(Vec3 p, Vec3 a, Vec3 b, double radius);
double sd_plane(Vec3 p, Vec3 unit_normal, double offset);           // dot(p, n) + offset

// Constructive solid geometry on SDFs. Union and intersection are exact on the outside, the
// subtraction removes b from a.
inline double op_union(double a, double b) { return std::min(a, b); }
inline double op_intersection(double a, double b) { return std::max(a, b); }
inline double op_subtraction(double a, double b) { return std::max(a, -b); }

// Blending. The polynomial smooth minimum rounds the junction over a width k. The R-functions,
// f u g = (f + g - sqrt(f^2 + g^2 - 2 alpha f g)) / (1 + alpha), tend to min(f, g) as
// alpha -> 1 and blend more for smaller alpha, and the intersection takes + instead of -.
double smooth_union(double a, double b, double k);
double smooth_intersection(double a, double b, double k);
double smooth_subtraction(double a, double b, double k);
double rfunction_union(double f, double g, double alpha);
double rfunction_intersection(double f, double g, double alpha);

// Fields of blobs, a sum of kernels of the distance r to each center. Each kernel is 1 at r = 0
// (except Blinn's, which is b) and falls to 0 at r = R (Blinn's only approaches 0). The surface is
// the set where the sum equals a level, with the inside above it.
enum class Kernel {
  Blinn,       // b exp(-a r^2), blobby molecules (Blinn 1982)
  Metaball,    // piecewise quadratic (Nishimura et al. 1985)
  SoftObject,  // sixth degree polynomial in r / R (Wyvill, McPheeters and Wyvill 1986)
  Wyvill       // (1 - r^2 / R^2)^3
};
double kernel(Kernel k, double r, double radius);
struct Blob {
  Vec3 center;
  double radius;
};
double blob_field(Vec3 p, const std::vector<Blob>& blobs, Kernel k);

// Deformations of space. Evaluating a field at twist(p) or bend(p) twists or bends the surface.
// They are not isometries, so the result is no longer an exact distance.
Vec3 twist(Vec3 p, double k);  // rotates each horizontal slice by k y around the y axis
Vec3 bend(Vec3 p, double k);   // rotates around the z axis by k x

// Gradient by central differences, and the unit normal of the level set.
Vec3 gradient(const Field& f, Vec3 p, double h = 1e-4);
Vec3 field_normal(const Field& f, Vec3 p, double h = 1e-4);

// A CSG tree whose leaves are fields and whose internal nodes are operators.
struct CsgNode {
  enum class Op { Leaf, Union, Intersection, Subtraction, SmoothUnion };
  Op op = Op::Leaf;
  Field leaf;
  std::shared_ptr<CsgNode> a, b;
  double k = 0;  // blending width of the smooth union
  double eval(Vec3 p) const;
};
std::shared_ptr<CsgNode> csg_leaf(Field f);
std::shared_ptr<CsgNode> csg(CsgNode::Op op, std::shared_ptr<CsgNode> a, std::shared_ptr<CsgNode> b,
                             double k = 0);

// Field sampled on a grid of n x n x n cells over a box, (n + 1)^3 values, each evaluated once
// although it belongs to up to eight cells.
struct Grid {
  Vec3 min, max;
  int n = 0;
  std::vector<double> values;
  size_t index(int i, int j, int k) const { return (size_t(k) * (n + 1) + j) * (n + 1) + i; }
  Vec3 point(int i, int j, int k) const {
    Vec3 t(double(i) / n, double(j) / n, double(k) / n);
    return min + (max - min) * t;
  }
  double value(int i, int j, int k) const { return values[index(i, j, k)]; }
};
Grid sample_grid(const Field& f, Vec3 min, Vec3 max, int n);

}  // namespace cg

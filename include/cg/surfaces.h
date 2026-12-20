// Parametric surfaces and subdivision.
#pragma once

#include <functional>
#include <vector>

#include "cg/math.h"
#include "cg/mesh.h"

namespace cg {

// Triangulates f over [0, 1]^2 with nu x nv cells. Normals come from the cross product of the
// partial derivatives, estimated by finite differences.
Mesh tessellate(const std::function<Vec3(double, double)>& f, int nu, int nv);

// Tensor product Bezier patch, sum_i sum_j B_i(u) B_j(v) P_ij. Evaluated with de Casteljau along
// each row of control points and then once more along the resulting column.
using ControlNet = std::vector<std::vector<Vec3>>;
Vec3 bezier_patch(const ControlNet& net, double u, double v);

// Tensor product NURBS surface.
struct NurbsSurface {
  ControlNet points;
  std::vector<std::vector<double>> weights;
  int order_u = 3, order_v = 3;
  std::vector<double> knots_u, knots_v;
  Vec3 eval(double u, double v) const;  // u, v in [0, 1]
};
// Exact torus as the product of two NURBS circles, the profile circle swept along the path circle.
NurbsSurface nurbs_torus(double major_radius, double minor_radius);

// One step of Catmull-Clark subdivision (1978). Every face gets a point at its centroid, every edge
// the average of its ends and of the points of its two faces, and every vertex of valence n moves
// to (Q + 2 R + (n - 3) P) / n, with Q the average of the points of its faces and R that of the
// midpoints of its edges. Each face of k vertices becomes k quads. On the boundary, edges take
// their midpoint and vertices 3/4 P + 1/8 of each boundary neighbor, which keeps the boundary a
// cubic B-spline.
PolyMesh catmull_clark(const PolyMesh& mesh);

}  // namespace cg

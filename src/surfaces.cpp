#include "cg/surfaces.h"

#include <map>
#include <utility>

#include "cg/curves.h"

namespace cg {

Mesh tessellate(const std::function<Vec3(double, double)>& f, int nu, int nv) {
  Mesh m;
  const double h = 1e-5;
  for (int j = 0; j <= nv; ++j)
    for (int i = 0; i <= nu; ++i) {
      double u = double(i) / nu, v = double(j) / nv;
      m.positions.push_back(f(u, v));
      // One-sided differences at the borders of the domain.
      double u0 = std::max(0.0, u - h), u1 = std::min(1.0, u + h);
      double v0 = std::max(0.0, v - h), v1 = std::min(1.0, v + h);
      Vec3 n = cross(f(u1, v) - f(u0, v), f(u, v1) - f(u, v0));
      double len = length(n);
      m.normals.push_back(len > 1e-30 ? n / len : Vec3(0, 1, 0));
      m.uvs.push_back({u, v});
    }
  auto id = [&](int i, int j) { return uint32_t(j * (nu + 1) + i); };
  for (int j = 0; j < nv; ++j)
    for (int i = 0; i < nu; ++i) {
      // Counter-clockwise when the normal du x dv points at the viewer.
      m.triangles.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
      m.triangles.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
    }
  return m;
}

Vec3 bezier_patch(const ControlNet& net, double u, double v) {
  std::vector<Vec3> column;
  for (const auto& row : net) column.push_back(de_casteljau(row, u));
  return de_casteljau(column, v);
}

Vec3 NurbsSurface::eval(double u, double v) const {
  auto [u0, u1] = bspline_domain(int(points.size()), order_u, knots_u);
  auto [v0, v1] = bspline_domain(int(points[0].size()), order_v, knots_v);
  double s = u0 + (u1 - u0) * u, t = v0 + (v1 - v0) * v;
  Vec3 num;
  double den = 0;
  for (size_t i = 0; i < points.size(); ++i) {
    double bu = bspline_basis(int(i), order_u, s, knots_u);
    if (bu == 0) continue;
    for (size_t j = 0; j < points[i].size(); ++j) {
      double b = bu * bspline_basis(int(j), order_v, t, knots_v) * weights[i][j];
      num += points[i][j] * b;
      den += b;
    }
  }
  return num / den;
}

NurbsSurface nurbs_torus(double R, double r) {
  NurbsCurve path = nurbs_circle({0, 0}, 1.0), profile = nurbs_circle({0, 0}, 1.0);
  NurbsSurface s;
  for (size_t i = 0; i < path.points.size(); ++i) {
    std::vector<Vec3> row;
    std::vector<double> w;
    Vec2 d = path.points[i];  // direction in the xz plane, scaled to reach the square
    for (size_t j = 0; j < profile.points.size(); ++j) {
      Vec2 q = profile.points[j];
      // Radius R + r q.x along d and height r q.y. The control points of the path lie on a square,
      // so both coordinates scale with it.
      row.push_back(Vec3(d.x * (R + r * q.x), r * q.y, -d.y * (R + r * q.x)));
      w.push_back(path.weights[i] * profile.weights[j]);
    }
    s.points.push_back(row);
    s.weights.push_back(w);
  }
  s.knots_u = path.knots;
  s.knots_v = profile.knots;
  return s;
}

PolyMesh catmull_clark(const PolyMesh& in) {
  using Edge = std::pair<uint32_t, uint32_t>;
  auto key = [](uint32_t a, uint32_t b) { return a < b ? Edge(a, b) : Edge(b, a); };
  size_t nv = in.positions.size(), nf = in.faces.size();

  // Face points.
  std::vector<Vec3> face_pt(nf);
  for (size_t f = 0; f < nf; ++f) {
    Vec3 c;
    for (uint32_t v : in.faces[f]) c += in.positions[v];
    face_pt[f] = c / double(in.faces[f].size());
  }

  // Edges with their faces.
  std::map<Edge, std::vector<size_t>> edge_faces;
  for (size_t f = 0; f < nf; ++f) {
    const auto& fv = in.faces[f];
    for (size_t i = 0; i < fv.size(); ++i) edge_faces[key(fv[i], fv[(i + 1) % fv.size()])].push_back(f);
  }

  PolyMesh out;
  out.positions.resize(nv);  // moved vertices keep their indices
  std::map<Edge, uint32_t> edge_id;
  for (const auto& [e, fs] : edge_faces) {
    Vec3 mid = (in.positions[e.first] + in.positions[e.second]) * 0.5;
    Vec3 p = fs.size() == 2 ? (in.positions[e.first] + in.positions[e.second] + face_pt[fs[0]] + face_pt[fs[1]]) * 0.25
                            : mid;
    edge_id[e] = uint32_t(out.positions.size());
    out.positions.push_back(p);
  }
  std::vector<uint32_t> face_id(nf);
  for (size_t f = 0; f < nf; ++f) {
    face_id[f] = uint32_t(out.positions.size());
    out.positions.push_back(face_pt[f]);
  }

  // Vertex points.
  std::vector<Vec3> sum_face(nv), sum_mid(nv), sum_boundary(nv);
  std::vector<int> n_face(nv, 0), n_edge(nv, 0), n_boundary(nv, 0);
  for (size_t f = 0; f < nf; ++f)
    for (uint32_t v : in.faces[f]) {
      sum_face[v] += face_pt[f];
      ++n_face[v];
    }
  for (const auto& [e, fs] : edge_faces) {
    Vec3 mid = (in.positions[e.first] + in.positions[e.second]) * 0.5;
    for (uint32_t v : {e.first, e.second}) {
      sum_mid[v] += mid;
      ++n_edge[v];
    }
    if (fs.size() == 1) {
      sum_boundary[e.first] += in.positions[e.second];
      sum_boundary[e.second] += in.positions[e.first];
      ++n_boundary[e.first];
      ++n_boundary[e.second];
    }
  }
  for (size_t v = 0; v < nv; ++v) {
    Vec3 p = in.positions[v];
    if (n_boundary[v] == 2)
      out.positions[v] = p * 0.75 + sum_boundary[v] * 0.125;
    else if (n_boundary[v] > 0 || n_face[v] == 0)
      out.positions[v] = p;  // corners and non-manifold boundary vertices stay put
    else {
      double n = n_edge[v];
      Vec3 q = sum_face[v] / double(n_face[v]), r = sum_mid[v] / n;
      out.positions[v] = (q + r * 2.0 + p * (n - 3)) / n;
    }
  }

  // Each face of k vertices becomes k quads around its face point.
  for (size_t f = 0; f < nf; ++f) {
    const auto& fv = in.faces[f];
    size_t k = fv.size();
    for (size_t i = 0; i < k; ++i) {
      uint32_t v = fv[i], next = fv[(i + 1) % k], prev = fv[(i + k - 1) % k];
      out.faces.push_back({v, edge_id[key(v, next)], face_id[f], edge_id[key(prev, v)]});
    }
  }
  return out;
}

}  // namespace cg

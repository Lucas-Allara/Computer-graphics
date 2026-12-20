#include "shapes.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "cg/curves.h"
#include "cg/implicit.h"
#include "cg/marching_cubes.h"
#include "cg/surfaces.h"
#include "imgui.h"

namespace engine {

namespace {

constexpr double kPi = 3.14159265358979323846;
const cg::Vec3 kLo(-2.0), kHi(2.0);  // the box of the implicit surfaces

std::string extension(const std::string& path) {
  std::string e = std::filesystem::path(path).extension().string();
  for (char& c : e) c = char(std::tolower(c));
  return e;
}

void normalize(cg::PolyMesh& m) { cg::normalize_to_unit_box(m.positions); }

// The model as polygons, for Catmull-Clark, or as triangles with the texture coordinates and
// normals of the file, with the longest side of its box equal to 2.
cg::PolyMesh model_polygons(const std::string& path) {
  const std::string e = extension(path);
  cg::PolyMesh p = e == ".obj"   ? cg::load_obj_polygons(path)
                   : e == ".off" ? cg::load_off(path)
                                 : cg::weld(cg::load_stl(path));
  normalize(p);
  return p;
}

cg::Mesh model_mesh(const std::string& path) {
  const std::string e = extension(path);
  cg::Mesh m = e == ".obj" ? cg::load_obj(path) : e == ".off" ? cg::triangulate(cg::load_off(path)) : cg::load_stl(path);
  cg::normalize_to_unit_box(m.positions);
  return m;
}

cg::PolyMesh quad_cube() {
  cg::PolyMesh p;
  for (int i = 0; i < 8; ++i) p.positions.push_back({i & 1 ? 1.0 : -1.0, i & 2 ? 1.0 : -1.0, i & 4 ? 1.0 : -1.0});
  p.faces = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
  return p;
}

cg::Mesh subdivide(cg::PolyMesh p, int steps) {
  for (int i = 0; i < steps; ++i) p = cg::catmull_clark(p);
  cg::Mesh m = cg::triangulate(p);
  cg::compute_vertex_normals(m);
  return m;
}

// A 4 x 4 net over a square whose four inner points rise by bulge.
cg::ControlNet bezier_net(double bulge) {
  cg::ControlNet net(4, std::vector<cg::Vec3>(4));
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double x = j - 1.5, z = i - 1.5;
      bool inner = (i == 1 || i == 2) && (j == 1 || j == 2);
      net[size_t(i)][size_t(j)] = cg::Vec3(x, inner ? bulge : 0.4 * std::sin(x + z), z) * 0.6;
    }
  return net;
}

// Circles that grow as they turn along a spiral.
cg::Vec3 seashell(double u, double v) {
  double t = 6 * kPi * u, a = 2 * kPi * v, e = std::exp(t / (6 * kPi));
  double c2 = std::cos(a / 2) * std::cos(a / 2);
  return {2 * (1 - e) * std::cos(t) * c2, 1 - std::exp(t / (3 * kPi)) - std::sin(a) + e * std::sin(a),
          2 * (e - 1) * std::sin(t) * c2};
}

std::vector<cg::Blob> balls(int i) {
  switch (i) {
    case 1: return {{{0, 0, 0}, 1.35}};
    case 2: return {{{-0.5, -0.3, 0}, 1.15}, {{0.5, -0.3, 0}, 1.15}, {{0, 0.55, 0}, 1.15}, {{0, 0, 0.65}, 0.85}};
    case 3: {
      std::vector<cg::Blob> b;
      for (int k = 0; k < 6; ++k) b.push_back({{0.9 * std::cos(k * kPi / 3), 0.9 * std::sin(k * kPi / 3), 0}, 0.95});
      return b;
    }
    default: return {{{-0.55, 0, 0}, 1.2}, {{0.55, 0, 0}, 1.2}};
  }
}

double sdf(int i, cg::Vec3 p) {
  switch (i) {
    case 0: return cg::sd_sphere(p, 0.7);
    case 1: return cg::sd_box(p, cg::Vec3(0.65));
    case 2: return cg::sd_round_box(p, cg::Vec3(0.5), 0.15);
    case 3: return cg::sd_torus(p, 0.6, 0.22);
    case 4: return cg::sd_cylinder(p, 0.45, 0.7);
    default: return cg::sd_capsule(p, cg::Vec3(0, -0.6, 0), cg::Vec3(0, 0.6, 0), 0.35);
  }
}

// Shape a at (-0.25, 0, 0) and shape b at the offset, combined after the deformation of space.
double csg(const Shape& s, cg::Vec3 p) {
  if (s.deformation == 1) p = cg::twist(p, s.amount);
  if (s.deformation == 2) p = cg::bend(p, s.amount);
  double da = sdf(s.a, p - cg::Vec3(-0.25, 0, 0)), db = sdf(s.b, p - s.offset);
  switch (s.operation) {
    case 0: return cg::op_union(da, db);
    case 1: return cg::op_intersection(da, db);
    case 2: return cg::op_subtraction(da, db);
    case 3: return cg::smooth_union(da, db, s.blend);
    case 4: return cg::smooth_intersection(da, db, s.blend);
    case 5: return cg::smooth_subtraction(da, db, s.blend);
    case 6: return cg::rfunction_union(da, db, s.alpha);
    default: return cg::rfunction_intersection(da, db, s.alpha);
  }
}

cg::Vec2 unit(cg::Vec2 v, cg::Vec2 fallback) {
  double l = cg::length(v);
  return l > 1e-12 ? v / l : fallback;
}

// The profile (r, y) turned around the y axis. Going up the profile, the outside is on its right,
// where the normal (dy, -dr) points.
cg::Mesh revolve(const std::vector<cg::Vec2>& q, int segments) {
  const int m = int(q.size());
  return cg::grid_mesh(segments, m - 1, [&](double u, double v, cg::Vec3& p, cg::Vec3& n) {
    const int j = std::clamp(int(std::lround(v * (m - 1))), 0, m - 1);
    const cg::Vec2 t = q[size_t(std::min(j + 1, m - 1))] - q[size_t(std::max(j - 1, 0))];
    const cg::Vec2 d = unit({t.y, -t.x}, {1, 0});
    const double a = 2 * kPi * u, r = std::max(q[size_t(j)].x, 0.0);
    p = {r * std::cos(a), q[size_t(j)].y, r * std::sin(a)};
    n = {d.x * std::cos(a), d.y, d.x * std::sin(a)};
  });
}

// The closed outline (x, z) = (a, -b) raised into a prism of the given depth along y, with walls
// whose normals point out of the counterclockwise outline and caps fanned from the centroid, which
// covers outlines that are star-shaped around it.
cg::Mesh extrude(std::vector<cg::Vec2> q, double depth) {
  if (q.size() > 2 && cg::length(q.back() - q.front()) < 1e-9) q.pop_back();
  double area = 0;
  for (size_t i = 0; i < q.size(); ++i) {
    const cg::Vec2 a = q[i], b = q[(i + 1) % q.size()];
    area += a.x * b.y - b.x * a.y;
  }
  if (area < 0) std::reverse(q.begin(), q.end());
  const int m = int(q.size());
  cg::Mesh mesh = cg::grid_mesh(m, 1, [&](double u, double v, cg::Vec3& p, cg::Vec3& n) {
    const int j = int(std::lround(u * m)) % m;
    const cg::Vec2 t = q[size_t((j + 1) % m)] - q[size_t((j + m - 1) % m)];
    const cg::Vec2 d = unit({t.y, -t.x}, {1, 0});
    p = {q[size_t(j)].x, (v - 0.5) * depth, -q[size_t(j)].y};
    n = {d.x, 0, -d.y};
  });
  cg::Vec2 c(0, 0);
  for (cg::Vec2 p : q) c = c + p / double(m);
  for (int side : {1, -1}) {
    const cg::Vec3 n(0, side, 0);
    const uint32_t base = uint32_t(mesh.positions.size());
    mesh.positions.push_back({c.x, side * depth / 2, -c.y});
    for (cg::Vec2 p : q) mesh.positions.push_back({p.x, side * depth / 2, -p.y});
    for (int i = 0; i <= m; ++i) {
      mesh.normals.push_back(n);
      const cg::Vec2 p = i == 0 ? c : q[size_t(i - 1)];
      mesh.uvs.push_back({0.5 + 0.4 * p.x, 0.5 - 0.4 * p.y});
    }
    for (int i = 0; i < m; ++i) {
      uint32_t a = base + 1 + uint32_t(i), b = base + 1 + uint32_t((i + 1) % m);
      const cg::Vec3 f = cg::cross(mesh.positions[a] - mesh.positions[base], mesh.positions[b] - mesh.positions[base]);
      if (cg::dot(f, n) < 0) std::swap(a, b);
      mesh.triangles.push_back({base, a, b});
    }
  }
  return mesh;
}

}  // namespace

const std::vector<std::string>& model_files() {
  static const std::vector<std::string> files = [] {
    std::vector<std::string> f;
    std::error_code ec;
    for (const auto& e : std::filesystem::recursive_directory_iterator("assets", ec)) {
      const std::string x = extension(e.path().string());
      if (e.is_regular_file() && (x == ".obj" || x == ".off" || x == ".stl")) f.push_back(e.path().string());
    }
    std::sort(f.begin(), f.end());
    return f;
  }();
  return files;
}

std::vector<cg::Vec2> profile_curve(const Shape& s) {
  std::vector<cg::Vec2> p = s.profile;
  const bool closed = s.kind == Shape::Extrusion;
  const int per = 16;
  if (p.size() < 2) return p;
  std::vector<cg::Vec2> out;
  switch (s.curve) {
    case 0: {
      // One Bezier curve of degree n - 1; a closed one comes back to the first point.
      if (closed) p.push_back(p[0]);
      const int m = per * int(p.size());
      for (int i = 0; i <= m; ++i) out.push_back(cg::bezier(p, double(i) / m));
      break;
    }
    case 1:
    case 2: {
      // Cubic B-spline, clamped so that it starts and ends at the end points, or closed by
      // repeating the first three points over a uniform knot vector. Every other point of the NURBS
      // curve, from the second, has the weight.
      std::vector<double> w(p.size(), 1.0);
      if (s.curve == 2)
        for (size_t i = 1; i < w.size(); i += 2) w[i] = s.weight;
      const int k = std::min(4, int(p.size()));
      if (closed)
        for (int i = 0; i < k - 1; ++i) p.push_back(p[size_t(i)]), w.push_back(w[size_t(i)]);
      const std::vector<double> knots = cg::uniform_knots(int(p.size()), k, !closed);
      const auto [t0, t1] = cg::bspline_domain(int(p.size()), k, knots);
      const int m = per * int(s.profile.size());
      for (int i = 0; i <= m; ++i) out.push_back(cg::nurbs(p, w, k, knots, t0 + (t1 - t0) * i / m));
      break;
    }
    case 3: {
      // The cardinal spline interpolates all but its end points, so those are repeated, or the
      // points wrapped around when the curve is closed.
      std::vector<cg::Vec2> q;
      if (closed) {
        q.push_back(p.back());
        q.insert(q.end(), p.begin(), p.end());
        q.push_back(p[0]);
        q.push_back(p[1]);
      } else {
        q.push_back(p[0]);
        q.insert(q.end(), p.begin(), p.end());
        q.push_back(p.back());
      }
      out = cg::cardinal_chain(q, s.tension, per);
      break;
    }
    default:
      // Natural cubic, starting along the first leg of the control polygon with no curvature.
      if (closed) p.push_back(p[0]);
      out = cg::natural_chain(p, p[1] - p[0], cg::Vec2(0, 0), per);
  }
  return out;
}

cg::Mesh build(const Shape& s) {
  cg::Mesh m;
  const int res = std::max(s.resolution, 3);
  switch (s.kind) {
    case Shape::Model: {
      const auto& files = model_files();
      if (files.empty()) {
        std::fprintf(stderr, "no models under assets/, using a torus\n");
        m = cg::make_torus(0.7, 0.3, 64, 32);
        break;
      }
      const std::string& path = files[size_t(std::clamp(s.model, 0, int(files.size()) - 1))];
      m = s.subdivision > 0 ? subdivide(model_polygons(path), s.subdivision) : model_mesh(path);
      break;
    }
    case Shape::Cube: m = s.subdivision > 0 ? subdivide(quad_cube(), s.subdivision) : cg::make_cube(); break;
    case Shape::Sphere: m = cg::make_uv_sphere(2 * res, res); break;
    case Shape::Torus: m = cg::make_torus(s.major, s.minor, 2 * res, res); break;
    case Shape::Plane: m = cg::make_plane(s.size, res); break;
    case Shape::BezierPatch: {
      const cg::ControlNet net = bezier_net(s.bulge);
      // u runs along the rows of the net, x, and v along its columns, z, so the parameters are
      // swapped to make dx x dz point up.
      m = cg::tessellate([&](double u, double v) { return cg::bezier_patch(net, v, u); }, res, res);
      break;
    }
    case Shape::NurbsTorus: {
      const cg::NurbsSurface t = cg::nurbs_torus(s.major, s.minor);
      m = cg::tessellate([&](double u, double v) { return t.eval(u, v); }, 2 * res, res);
      break;
    }
    case Shape::Seashell: {
      // Scaled to a longest side of 2 around the origin.
      cg::Vec3 lo(1e30), hi(-1e30);
      for (int i = 0; i <= 120; ++i)
        for (int j = 0; j <= 24; ++j) {
          cg::Vec3 p = seashell(i / 120.0, j / 24.0);
          lo = cg::min(lo, p), hi = cg::max(hi, p);
        }
      const cg::Vec3 c = (lo + hi) * 0.5;
      const double k = 2 / cg::max_component(hi - lo);
      m = cg::tessellate([&](double u, double v) { return (seashell(u, v) - c) * k; }, 5 * res, res);
      break;
    }
    case Shape::Metaballs: {
      const cg::Kernel kernels[] = {cg::Kernel::Wyvill, cg::Kernel::Blinn, cg::Kernel::Metaball, cg::Kernel::SoftObject};
      const std::vector<cg::Blob> b = balls(s.balls);
      const cg::Kernel k = kernels[std::clamp(s.kernel, 0, 3)];
      m = cg::marching_cubes(cg::sample_grid([&](cg::Vec3 p) { return cg::blob_field(p, b, k); }, kLo, kHi, s.cells), s.level, false).mesh;
      break;
    }
    case Shape::Csg:
      m = cg::marching_cubes(cg::sample_grid([&](cg::Vec3 p) { return csg(s, p); }, kLo, kHi, s.cells), 0, true).mesh;
      break;
    case Shape::Revolution: m = revolve(profile_curve(s), 2 * res); break;
    case Shape::Extrusion: m = extrude(profile_curve(s), s.depth); break;
  }
  if (m.normals.size() != m.positions.size()) cg::compute_vertex_normals(m);
  return m;
}

std::vector<Param> shape_params(Shape& s) {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> n;
    for (const std::string& f : model_files()) n.push_back(std::filesystem::path(f).stem().string());
    return n;
  }();
  std::vector<const char*> models;
  for (const std::string& n : names) models.push_back(n.c_str());

  std::vector<Param> p = {choice("shape", s.kind,
                                 {"model", "cube", "sphere", "torus", "plane", "Bezier patch", "NURBS torus", "seashell",
                                  "metaballs", "CSG", "revolution", "extrusion"})};
  const std::vector<const char*> sdfs = {"sphere", "box", "rounded box", "torus", "cylinder", "capsule"};
  const std::vector<const char*> curves = {"Bezier", "B-spline", "NURBS", "cardinal", "natural cubic"};
  switch (s.kind) {
    case Shape::Model:
      if (!models.empty()) p.push_back(choice("model", s.model, models));
      p.push_back(integer("subdivision", s.subdivision, 0, 3));
      break;
    case Shape::Cube: p.push_back(integer("subdivision", s.subdivision, 0, 5)); break;
    case Shape::Sphere:
    case Shape::BezierPatch:
    case Shape::Seashell:
      if (s.kind == Shape::BezierPatch) p.push_back(number("bulge", s.bulge, -2, 3));
      p.push_back(integer("resolution", s.resolution, 3, 128));
      break;
    case Shape::Torus:
    case Shape::NurbsTorus:
      p.push_back(number("major radius", s.major, 0.1, 1.5));
      p.push_back(number("minor radius", s.minor, 0.02, 1));
      p.push_back(integer("resolution", s.resolution, 3, 128));
      break;
    case Shape::Plane:
      p.push_back(number("half size", s.size, 0.5, 100, true));
      p.push_back(integer("resolution", s.resolution, 1, 200));
      break;
    case Shape::Metaballs:
      p.push_back(choice("balls", s.balls, {"two", "one", "cluster", "ring"}));
      p.push_back(choice("kernel", s.kernel, {"Wyvill", "Blinn", "metaball", "soft object"}));
      p.push_back(number("level", s.level, 0.05, 1.5));
      p.push_back(integer("cells", s.cells, 8, 128));
      break;
    case Shape::Csg:
      p.push_back(choice("a", s.a, sdfs));
      p.push_back(choice("b", s.b, sdfs));
      p.push_back(vector("offset", s.offset));
      p.push_back(choice("operation", s.operation,
                         {"union", "intersection", "subtraction", "smooth union", "smooth intersection",
                          "smooth subtraction", "R-function union", "R-function intersection"}));
      if (s.operation >= 3 && s.operation <= 5) p.push_back(number("blend", s.blend, 0.01, 1));
      if (s.operation >= 6) p.push_back(number("alpha", s.alpha, 0, 1));
      p.push_back(choice("deformation", s.deformation, {"none", "twist", "bend"}));
      if (s.deformation) p.push_back(number("amount", s.amount, -3, 3));
      p.push_back(integer("cells", s.cells, 8, 128));
      break;
    case Shape::Revolution:
    case Shape::Extrusion:
      p.push_back(choice("curve", s.curve, curves));
      if (s.curve == 2) p.push_back(number("weight", s.weight, 0.1, 10, true));
      if (s.curve == 3) p.push_back(number("tension", s.tension, -1, 1));
      if (s.kind == Shape::Revolution) p.push_back(integer("resolution", s.resolution, 3, 128));
      if (s.kind == Shape::Extrusion) p.push_back(number("depth", s.depth, 0.05, 2));
      break;
  }
  return p;
}

bool profile_editor(Shape& s) {
  const float w = ImGui::GetContentRegionAvail().x;
  const ImVec2 o = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("profile", ImVec2(w, w));
  ImDrawList* dl = ImGui::GetWindowDrawList();
  auto screen = [&](cg::Vec2 q) { return ImVec2(o.x + float((q.x + 1.2) / 2.4) * w, o.y + float((1.2 - q.y) / 2.4) * w); };
  auto world = [&](ImVec2 m) { return cg::Vec2((m.x - o.x) / w * 2.4 - 1.2, 1.2 - (m.y - o.y) / w * 2.4); };
  dl->AddRectFilled(o, ImVec2(o.x + w, o.y + w), IM_COL32(24, 26, 30, 255));
  const ImU32 axis = IM_COL32(70, 74, 82, 255);
  dl->AddLine(screen({0, -1.2}), screen({0, 1.2}), axis);
  if (s.kind == Shape::Extrusion) dl->AddLine(screen({-1.2, 0}), screen({1.2, 0}), axis);
  for (size_t i = 0; i + 1 < s.profile.size(); ++i)
    dl->AddLine(screen(s.profile[i]), screen(s.profile[i + 1]), IM_COL32(110, 115, 125, 255));
  const std::vector<cg::Vec2> c = profile_curve(s);
  for (size_t i = 0; i + 1 < c.size(); ++i) dl->AddLine(screen(c[i]), screen(c[i + 1]), IM_COL32(240, 170, 80, 255), 2);

  int& grabbed = *ImGui::GetStateStorage()->GetIntRef(ImGui::GetID("grabbed"), -1);
  const ImVec2 mouse = ImGui::GetIO().MousePos;
  if (ImGui::IsItemActivated()) {
    grabbed = -1;
    float best = 12 * ImGui::GetIO().FontGlobalScale * ImGui::GetFontSize() / 13;
    for (size_t i = 0; i < s.profile.size(); ++i) {
      ImVec2 p = screen(s.profile[i]);
      float d = std::hypot(p.x - mouse.x, p.y - mouse.y);
      if (d < best) best = d, grabbed = int(i);
    }
  }
  bool changed = false;
  if (ImGui::IsItemActive() && grabbed >= 0 && grabbed < int(s.profile.size())) {
    cg::Vec2 q = world(mouse);
    q.x = std::clamp(q.x, s.kind == Shape::Revolution ? 0.0 : -1.2, 1.2);
    q.y = std::clamp(q.y, -1.2, 1.2);
    if (cg::length(q - s.profile[size_t(grabbed)]) > 1e-9) s.profile[size_t(grabbed)] = q, changed = true;
  }
  if (!ImGui::IsItemActive()) grabbed = -1;
  for (size_t i = 0; i < s.profile.size(); ++i)
    dl->AddCircleFilled(screen(s.profile[i]), 5, int(i) == grabbed ? IM_COL32(255, 220, 120, 255) : IM_COL32(230, 232, 236, 255));

  // A new point goes halfway along the last leg of the control polygon.
  if (ImGui::Button("add point") && s.profile.size() >= 2) {
    const cg::Vec2 a = s.profile[s.profile.size() - 2], b = s.profile.back();
    s.profile.insert(s.profile.end() - 1, (a + b) * 0.5);
    changed = true;
  }
  ImGui::SameLine();
  if (ImGui::Button("remove point") && s.profile.size() > 3) {
    s.profile.erase(s.profile.end() - 2);
    changed = true;
  }
  return changed;
}

}  // namespace engine

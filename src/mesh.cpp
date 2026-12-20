#include "cg/mesh.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace cg {

namespace {

constexpr double kHuge = 1e300;

std::ifstream open_in(const std::string& path, bool binary = false) {
  std::ifstream in(path, binary ? std::ios::binary : std::ios::in);
  if (!in) throw std::runtime_error("cannot read " + path);
  return in;
}

std::ofstream open_out(const std::string& path, bool binary = false) {
  std::ofstream out(path, binary ? std::ios::binary : std::ios::out);
  if (!out) throw std::runtime_error("cannot write " + path);
  return out;
}

// One corner of an OBJ face, with zero-based indices and -1 for a missing attribute.
struct Corner {
  int v = -1, vt = -1, vn = -1;
  bool operator<(const Corner& o) const { return std::tie(v, vt, vn) < std::tie(o.v, o.vt, o.vn); }
};

struct ObjData {
  std::vector<Vec3> v, vn;
  std::vector<Vec2> vt;
  std::vector<std::vector<Corner>> faces;
};

int obj_index(const std::string& s, size_t count) {
  if (s.empty()) return -1;
  int i = std::stoi(s);
  return i > 0 ? i - 1 : int(count) + i;  // negative indices count from the end
}

ObjData parse_obj(const std::string& path) {
  std::ifstream in = open_in(path);
  ObjData d;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string tag;
    ss >> tag;
    if (tag == "v") {
      Vec3 p;
      ss >> p.x >> p.y >> p.z;
      d.v.push_back(p);
    } else if (tag == "vt") {
      Vec2 t;
      ss >> t.x >> t.y;
      d.vt.push_back({t.x, 1.0 - t.y});
    } else if (tag == "vn") {
      Vec3 n;
      ss >> n.x >> n.y >> n.z;
      d.vn.push_back(n);
    } else if (tag == "f") {
      std::vector<Corner> face;
      std::string tok;
      while (ss >> tok) {
        std::string parts[3];
        int k = 0;
        for (char c : tok) {
          if (c == '/')
            ++k;
          else if (k < 3)
            parts[k] += c;
        }
        face.push_back({obj_index(parts[0], d.v.size()), obj_index(parts[1], d.vt.size()),
                        obj_index(parts[2], d.vn.size())});
      }
      if (face.size() >= 3) d.faces.push_back(face);
    }
  }
  return d;
}

}  // namespace

Mesh load_obj(const std::string& path) {
  ObjData d = parse_obj(path);
  bool has_vt = !d.vt.empty(), has_vn = !d.vn.empty();
  for (const auto& f : d.faces)
    for (const Corner& c : f) {
      if (c.vt < 0) has_vt = false;
      if (c.vn < 0) has_vn = false;
    }
  Mesh m;
  std::map<Corner, uint32_t> ids;
  auto vertex = [&](Corner c) {
    if (!has_vt) c.vt = -1;
    if (!has_vn) c.vn = -1;
    auto it = ids.find(c);
    if (it != ids.end()) return it->second;
    uint32_t id = uint32_t(m.positions.size());
    m.positions.push_back(d.v.at(c.v));
    if (has_vt) m.uvs.push_back(d.vt.at(c.vt));
    if (has_vn) m.normals.push_back(normalize(d.vn.at(c.vn)));
    ids[c] = id;
    return id;
  };
  for (const auto& f : d.faces)
    for (size_t i = 1; i + 1 < f.size(); ++i) m.triangles.push_back({vertex(f[0]), vertex(f[i]), vertex(f[i + 1])});
  if (!has_vn) compute_vertex_normals(m);
  return m;
}

PolyMesh load_obj_polygons(const std::string& path) {
  ObjData d = parse_obj(path);
  PolyMesh m;
  m.positions = d.v;
  for (const auto& f : d.faces) {
    std::vector<uint32_t> face;
    for (const Corner& c : f) face.push_back(uint32_t(c.v));
    m.faces.push_back(face);
  }
  return m;
}

void save_obj(const Mesh& m, const std::string& path) {
  std::ofstream out = open_out(path);
  out.precision(9);
  for (Vec3 p : m.positions) out << "v " << p.x << ' ' << p.y << ' ' << p.z << '\n';
  for (Vec2 t : m.uvs) out << "vt " << t.x << ' ' << 1.0 - t.y << '\n';
  for (Vec3 n : m.normals) out << "vn " << n.x << ' ' << n.y << ' ' << n.z << '\n';
  bool vt = !m.uvs.empty(), vn = !m.normals.empty();
  for (const auto& t : m.triangles) {
    out << 'f';
    for (uint32_t i : t) {
      out << ' ' << i + 1;
      if (vt || vn) out << '/' << (vt ? std::to_string(i + 1) : "");
      if (vn) out << '/' << i + 1;
    }
    out << '\n';
  }
}

void save_obj(const PolyMesh& m, const std::string& path) {
  std::ofstream out = open_out(path);
  out.precision(9);
  for (Vec3 p : m.positions) out << "v " << p.x << ' ' << p.y << ' ' << p.z << '\n';
  for (const auto& f : m.faces) {
    out << 'f';
    for (uint32_t i : f) out << ' ' << i + 1;
    out << '\n';
  }
}

PolyMesh load_off(const std::string& path) {
  std::ifstream in = open_in(path);
  std::string header;
  in >> header;
  if (header != "OFF") throw std::runtime_error(path + " is not an OFF file");
  size_t nv, nf, ne;
  in >> nv >> nf >> ne;
  PolyMesh m;
  m.positions.resize(nv);
  for (Vec3& p : m.positions) in >> p.x >> p.y >> p.z;
  m.faces.resize(nf);
  for (auto& f : m.faces) {
    size_t k;
    in >> k;
    f.resize(k);
    for (uint32_t& i : f) in >> i;
  }
  if (!in) throw std::runtime_error("truncated OFF file " + path);
  return m;
}

void save_off(const PolyMesh& m, const std::string& path) {
  std::ofstream out = open_out(path);
  out.precision(9);
  out << "OFF\n" << m.positions.size() << ' ' << m.faces.size() << " 0\n";
  for (Vec3 p : m.positions) out << p.x << ' ' << p.y << ' ' << p.z << '\n';
  for (const auto& f : m.faces) {
    out << f.size();
    for (uint32_t i : f) out << ' ' << i;
    out << '\n';
  }
}

Mesh load_stl(const std::string& path) {
  std::ifstream in = open_in(path, true);
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<Vec3> corners;
  bool binary = false;
  if (data.size() >= 84) {
    uint32_t n;
    std::memcpy(&n, data.data() + 80, 4);
    binary = data.size() == 84 + size_t(n) * 50;
  }
  if (binary) {
    uint32_t n;
    std::memcpy(&n, data.data() + 80, 4);
    for (uint32_t t = 0; t < n; ++t) {
      float f[12];
      std::memcpy(f, data.data() + 84 + size_t(t) * 50, sizeof f);
      for (int k = 0; k < 3; ++k) corners.push_back({f[3 + 3 * k], f[4 + 3 * k], f[5 + 3 * k]});
    }
  } else {
    std::istringstream ss(data);
    std::string tok;
    while (ss >> tok)
      if (tok == "vertex") {
        Vec3 p;
        ss >> p.x >> p.y >> p.z;
        corners.push_back(p);
      }
  }
  // The coordinates are floats, so copies of a vertex may differ in the last bits. They are welded
  // with a tolerance relative to the size of the model.
  Mesh soup;
  soup.positions = corners;
  for (uint32_t i = 0; i + 2 < corners.size(); i += 3) soup.triangles.push_back({i, i + 1, i + 2});
  Vec3 lo(kHuge), hi(-kHuge);
  for (Vec3 p : corners) lo = min(lo, p), hi = max(hi, p);
  double eps = corners.empty() ? 1.0 : std::max(1e-12, 1e-6 * length(hi - lo));
  return triangulate(weld(soup, eps));
}

void save_stl(const Mesh& m, const std::string& path) {
  std::ofstream out = open_out(path, true);
  char header[80] = "binary STL";
  out.write(header, 80);
  uint32_t n = uint32_t(m.triangles.size());
  out.write(reinterpret_cast<const char*>(&n), 4);
  for (size_t t = 0; t < m.triangles.size(); ++t) {
    Vec3 nrm = face_normal(m, t);
    float f[12] = {float(nrm.x), float(nrm.y), float(nrm.z)};
    for (int k = 0; k < 3; ++k) {
      Vec3 p = m.positions[m.triangles[t][k]];
      f[3 + 3 * k] = float(p.x);
      f[4 + 3 * k] = float(p.y);
      f[5 + 3 * k] = float(p.z);
    }
    out.write(reinterpret_cast<const char*>(f), sizeof f);
    uint16_t attr = 0;
    out.write(reinterpret_cast<const char*>(&attr), 2);
  }
}

std::vector<uint32_t> index_buffer(const Mesh& m) {
  std::vector<uint32_t> idx;
  idx.reserve(3 * m.triangles.size());
  for (const auto& t : m.triangles) idx.insert(idx.end(), t.begin(), t.end());
  return idx;
}

PolyMesh to_poly(const Mesh& m) {
  PolyMesh p;
  p.positions = m.positions;
  for (const auto& t : m.triangles) p.faces.push_back({t[0], t[1], t[2]});
  return p;
}

PolyMesh weld(const Mesh& m, double eps) {
  PolyMesh p;
  std::map<std::array<long long, 3>, uint32_t> ids;
  std::vector<uint32_t> remap(m.positions.size());
  for (size_t i = 0; i < m.positions.size(); ++i) {
    Vec3 q = m.positions[i] / eps;
    std::array<long long, 3> key = {std::llround(q.x), std::llround(q.y), std::llround(q.z)};
    auto [it, added] = ids.insert({key, uint32_t(p.positions.size())});
    if (added) p.positions.push_back(m.positions[i]);
    remap[i] = it->second;
  }
  for (const auto& t : m.triangles) {
    uint32_t a = remap[t[0]], b = remap[t[1]], c = remap[t[2]];
    if (a != b && b != c && a != c) p.faces.push_back({a, b, c});
  }
  return p;
}

Mesh triangulate(const PolyMesh& p) {
  Mesh m;
  m.positions = p.positions;
  for (const auto& f : p.faces)
    for (size_t i = 1; i + 1 < f.size(); ++i) m.triangles.push_back({f[0], f[i], f[i + 1]});
  compute_vertex_normals(m);
  return m;
}

Vec3 face_normal(const Mesh& m, size_t t) {
  const auto& tri = m.triangles[t];
  Vec3 n = cross(m.positions[tri[1]] - m.positions[tri[0]], m.positions[tri[2]] - m.positions[tri[0]]);
  double len = length(n);
  return len > 0 ? n / len : Vec3(0.0);
}

void compute_vertex_normals(Mesh& m) {
  m.normals.assign(m.positions.size(), Vec3(0.0));
  for (const auto& t : m.triangles) {
    Vec3 n = cross(m.positions[t[1]] - m.positions[t[0]], m.positions[t[2]] - m.positions[t[0]]);
    for (uint32_t i : t) m.normals[i] += n;
  }
  for (Vec3& n : m.normals) {
    double len = length(n);
    n = len > 0 ? n / len : Vec3(0, 0, 1);
  }
}

Mesh unweld(const Mesh& m) {
  Mesh out;
  for (size_t t = 0; t < m.triangles.size(); ++t) {
    Vec3 n = face_normal(m, t);
    std::array<uint32_t, 3> tri;
    for (int k = 0; k < 3; ++k) {
      uint32_t i = m.triangles[t][k];
      tri[k] = uint32_t(out.positions.size());
      out.positions.push_back(m.positions[i]);
      out.normals.push_back(n);
      if (!m.uvs.empty()) out.uvs.push_back(m.uvs[i]);
    }
    out.triangles.push_back(tri);
  }
  return out;
}

void normalize_to_unit_box(std::vector<Vec3>& positions) {
  if (positions.empty()) return;
  Vec3 lo = positions[0], hi = positions[0];
  for (Vec3 p : positions) {
    lo = min(lo, p);
    hi = max(hi, p);
  }
  Vec3 c = (lo + hi) * 0.5;
  double s = 2.0 / max_component(hi - lo);
  for (Vec3& p : positions) p = (p - c) * s;
}

Mesh grid_mesh(int nu, int nv, const std::function<void(double, double, Vec3&, Vec3&)>& f) {
  Mesh m;
  for (int j = 0; j <= nv; ++j)
    for (int i = 0; i <= nu; ++i) {
      double u = double(i) / nu, v = double(j) / nv;
      Vec3 p, n;
      f(u, v, p, n);
      m.positions.push_back(p);
      m.normals.push_back(n);
      m.uvs.push_back({u, v});
    }
  auto id = [&](int i, int j) { return uint32_t(j * (nu + 1) + i); };
  auto add = [&](uint32_t a, uint32_t b, uint32_t c) {
    Vec3 n = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
    if (dot(n, n) < 1e-24) return;  // collapsed at a pole
    if (dot(n, m.normals[a] + m.normals[b] + m.normals[c]) < 0) std::swap(b, c);
    m.triangles.push_back({a, b, c});
  };
  for (int j = 0; j < nv; ++j)
    for (int i = 0; i < nu; ++i) {
      add(id(i, j), id(i, j + 1), id(i + 1, j + 1));
      add(id(i, j), id(i + 1, j + 1), id(i + 1, j));
    }
  return m;
}


Mesh make_cube() {
  Mesh m;
  const Vec3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  for (Vec3 n : normals) {
    // Two axes of the face such that u x v = n, so the corners run counter-clockwise from outside.
    Vec3 u = std::fabs(n.y) > 0.5 ? Vec3(1, 0, 0) : cross(Vec3(0, 1, 0), n);
    Vec3 v = cross(n, u);
    uint32_t base = uint32_t(m.positions.size());
    const double corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (auto& c : corners) {
      m.positions.push_back(n + u * c[0] + v * c[1]);
      m.normals.push_back(n);
      m.uvs.push_back({0.5 * (c[0] + 1), 0.5 * (1 - c[1])});
    }
    m.triangles.push_back({base, base + 1, base + 2});
    m.triangles.push_back({base, base + 2, base + 3});
  }
  return m;
}

Mesh make_uv_sphere(int slices, int stacks) {
  return grid_mesh(slices, stacks, [](double u, double v, Vec3& p, Vec3& n) {
    double phi = 2 * kPi * u, theta = kPi * v;
    n = p = {std::sin(theta) * std::sin(phi), std::cos(theta), std::sin(theta) * std::cos(phi)};
  });
}

Mesh make_torus(double R, double r, int segments, int sides) {
  return grid_mesh(segments, sides, [R, r](double u, double v, Vec3& p, Vec3& n) {
    double a = 2 * kPi * u, b = 2 * kPi * v;
    Vec3 dir(std::cos(a), 0, -std::sin(a));
    n = dir * std::cos(b) + Vec3(0, std::sin(b), 0);
    p = dir * R + n * r;
  });
}

Mesh make_plane(double h, int cells) {
  return grid_mesh(cells, cells, [h](double u, double v, Vec3& p, Vec3& n) {
    p = {(2 * u - 1) * h, 0, (2 * v - 1) * h};
    n = {0, 1, 0};
  });
}

std::vector<uint32_t> grid_strip(int cols, int rows) {
  std::vector<uint32_t> s;
  auto id = [&](int r, int c) { return uint32_t(r * (cols + 1) + c); };
  for (int r = 0; r < rows; ++r) {
    if (r > 0) {
      s.push_back(s.back());          // repeat the last vertex of the previous row
      s.push_back(id(r + 1, 0));      // and the first of this one
    }
    for (int c = 0; c <= cols; ++c) {
      s.push_back(id(r + 1, c));
      s.push_back(id(r, c));
    }
  }
  return s;
}

std::vector<std::array<uint32_t, 3>> strip_to_triangles(const std::vector<uint32_t>& s) {
  std::vector<std::array<uint32_t, 3>> t;
  for (size_t i = 0; i + 2 < s.size(); ++i) {
    std::array<uint32_t, 3> tri = i % 2 == 0 ? std::array<uint32_t, 3>{s[i], s[i + 1], s[i + 2]}
                                             : std::array<uint32_t, 3>{s[i + 1], s[i], s[i + 2]};
    if (tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]) t.push_back(tri);
  }
  return t;
}

std::vector<uint32_t> feature_edges(const Mesh& m, Vec3 eye, double crease_cos) {
  // The triangles of every edge, keyed by its two vertices in increasing order.
  std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> faces_of;
  for (size_t t = 0; t < m.triangles.size(); ++t)
    for (int k = 0; k < 3; ++k) {
      uint32_t a = m.triangles[t][k], b = m.triangles[t][(k + 1) % 3];
      faces_of[{std::min(a, b), std::max(a, b)}].push_back(t);
    }
  std::vector<uint32_t> lines;
  for (const auto& [edge, faces] : faces_of) {
    if (faces.size() != 2) continue;
    Vec3 n0 = face_normal(m, faces[0]), n1 = face_normal(m, faces[1]);
    Vec3 e = eye - (m.positions[edge.first] + m.positions[edge.second]) * 0.5;
    if (dot(e, n0) * dot(e, n1) <= 0 || dot(n0, n1) <= crease_cos) {
      lines.push_back(edge.first);
      lines.push_back(edge.second);
    }
  }
  return lines;
}

std::vector<std::array<uint32_t, 3>> fan_to_triangles(const std::vector<uint32_t>& f) {
  std::vector<std::array<uint32_t, 3>> t;
  for (size_t i = 1; i + 1 < f.size(); ++i) t.push_back({f[0], f[i], f[i + 1]});
  return t;
}

}  // namespace cg

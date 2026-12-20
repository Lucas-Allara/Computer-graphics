#include "cg/halfedge.h"

#include <algorithm>
#include <map>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cg {

namespace {

using Edge = std::pair<uint32_t, uint32_t>;

Edge undirected(uint32_t a, uint32_t b) { return a < b ? Edge(a, b) : Edge(b, a); }

bool has_directed(const std::vector<uint32_t>& f, uint32_t a, uint32_t b) {
  for (size_t i = 0; i < f.size(); ++i)
    if (f[i] == a && f[(i + 1) % f.size()] == b) return true;
  return false;
}

}  // namespace

int orient_consistently(std::vector<std::vector<uint32_t>>& faces) {
  std::map<Edge, std::vector<int>> edge_faces;
  for (size_t f = 0; f < faces.size(); ++f)
    for (size_t i = 0; i < faces[f].size(); ++i)
      edge_faces[undirected(faces[f][i], faces[f][(i + 1) % faces[f].size()])].push_back(int(f));
  for (const auto& [e, fs] : edge_faces)
    if (fs.size() > 2) return -1;

  std::vector<char> visited(faces.size(), 0);
  int flips = 0;
  for (size_t start = 0; start < faces.size(); ++start) {
    if (visited[start]) continue;
    visited[start] = 1;
    std::queue<int> q;
    q.push(int(start));
    while (!q.empty()) {
      int f = q.front();
      q.pop();
      const auto& fv = faces[f];
      for (size_t i = 0; i < fv.size(); ++i) {
        uint32_t a = fv[i], b = fv[(i + 1) % fv.size()];
        for (int g : edge_faces[undirected(a, b)]) {
          if (g == f) continue;
          // g agrees with f when it traverses the shared edge as b -> a.
          bool agrees = !has_directed(faces[g], a, b);
          if (visited[g]) {
            if (!agrees) return -1;  // a Moebius strip or a Klein bottle
            continue;
          }
          if (!agrees) {
            std::reverse(faces[g].begin(), faces[g].end());
            ++flips;
          }
          visited[g] = 1;
          q.push(g);
        }
      }
    }
  }
  return flips;
}

HalfedgeMesh HalfedgeMesh::build(const PolyMesh& mesh) {
  HalfedgeMesh m;
  for (Vec3 p : mesh.positions) m.vertices_.push_back({p, -1});
  std::map<Edge, int> directed;
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    const auto& fv = mesh.faces[f];
    int k = int(fv.size()), base = int(m.halfedges_.size());
    if (k < 3) throw std::invalid_argument("a face needs at least three vertices");
    m.faces_.push_back({base});
    for (int i = 0; i < k; ++i) {
      Halfedge h;
      h.origin = int(fv[i]);
      h.face = int(f);
      h.next = base + (i + 1) % k;
      h.prev = base + (i + k - 1) % k;
      m.halfedges_.push_back(h);
      Edge e(fv[i], fv[(i + 1) % k]);
      if (!directed.insert({e, base + i}).second)
        throw std::invalid_argument("edge " + std::to_string(e.first) + "-" + std::to_string(e.second) +
                                    " is traversed twice in the same direction");
    }
  }
  for (auto& [e, h] : directed) {
    auto it = directed.find({e.second, e.first});
    if (it != directed.end()) m.halfedges_[h].twin = it->second;
  }
  int boundary = 0;
  for (size_t h = 0; h < m.halfedges_.size(); ++h) {
    const Halfedge& he = m.halfedges_[h];
    if (he.twin < 0) ++boundary;
    Vertex& v = m.vertices_[he.origin];
    if (v.halfedge < 0 || he.twin < 0) v.halfedge = int(h);
  }
  m.num_edges_ = boundary + (int(m.halfedges_.size()) - boundary) / 2;
  return m;
}

std::vector<int> HalfedgeMesh::face_vertices(int f) const {
  std::vector<int> r;
  int h = faces_[f].halfedge;
  do {
    r.push_back(halfedges_[h].origin);
    h = halfedges_[h].next;
  } while (h != faces_[f].halfedge);
  return r;
}

std::vector<int> HalfedgeMesh::face_neighbors(int f) const {
  std::vector<int> r;
  int h = faces_[f].halfedge;
  do {
    if (halfedges_[h].twin >= 0) r.push_back(halfedges_[halfedges_[h].twin].face);
    h = halfedges_[h].next;
  } while (h != faces_[f].halfedge);
  return r;
}

// Rotation around a vertex. prev(h) ends at the vertex, and its twin starts there in the next face.
std::vector<int> HalfedgeMesh::outgoing(int v) const {
  std::vector<int> r;
  int start = vertices_[v].halfedge;
  if (start < 0) return r;
  int h = start;
  do {
    r.push_back(h);
    h = halfedges_[halfedges_[h].prev].twin;
  } while (h >= 0 && h != start);
  return r;
}

std::vector<int> HalfedgeMesh::vertex_neighbors(int v) const {
  std::vector<int> r;
  std::vector<int> out = outgoing(v);
  for (int h : out) r.push_back(halfedges_[halfedges_[h].next].origin);
  // On the boundary the walk stops at an incoming edge without twin, whose origin is the last
  // neighbor.
  if (!out.empty()) {
    int last_in = halfedges_[out.back()].prev;
    if (halfedges_[last_in].twin < 0) r.push_back(halfedges_[last_in].origin);
  }
  return r;
}

std::vector<int> HalfedgeMesh::vertex_faces(int v) const {
  std::vector<int> r;
  for (int h : outgoing(v)) r.push_back(halfedges_[h].face);
  return r;
}

bool HalfedgeMesh::adjacent(int a, int b) const {
  std::vector<int> n = vertex_neighbors(a);
  return std::find(n.begin(), n.end(), b) != n.end();
}

std::vector<std::vector<int>> HalfedgeMesh::boundary_loops() const {
  std::vector<std::vector<int>> loops;
  std::vector<char> seen(halfedges_.size(), 0);
  for (size_t s = 0; s < halfedges_.size(); ++s) {
    if (halfedges_[s].twin >= 0 || seen[s]) continue;
    std::vector<int> loop;
    int h = int(s);
    while (!seen[h]) {
      seen[h] = 1;
      loop.push_back(halfedges_[h].origin);
      // Next boundary half-edge, the one leaving the end of h without a twin.
      int n = halfedges_[h].next;
      while (halfedges_[n].twin >= 0) n = halfedges_[halfedges_[n].twin].next;
      h = n;
    }
    loops.push_back(loop);
  }
  return loops;
}

bool HalfedgeMesh::is_closed() const {
  return std::all_of(halfedges_.begin(), halfedges_.end(), [](const Halfedge& h) { return h.twin >= 0; });
}

bool HalfedgeMesh::vertex_is_manifold(int v) const {
  int total = 0;
  for (const Halfedge& h : halfedges_)
    if (h.origin == v) ++total;
  return int(outgoing(v).size()) == total;
}

int HalfedgeMesh::euler_characteristic() const {
  int used = 0;
  for (const Vertex& v : vertices_)
    if (v.halfedge >= 0) ++used;
  return used - num_edges_ + int(faces_.size());
}

int HalfedgeMesh::connected_components() const {
  std::vector<char> seen(faces_.size(), 0);
  int count = 0;
  for (size_t s = 0; s < faces_.size(); ++s) {
    if (seen[s]) continue;
    ++count;
    std::queue<int> q;
    q.push(int(s));
    seen[s] = 1;
    while (!q.empty()) {
      int f = q.front();
      q.pop();
      for (int g : face_neighbors(f))
        if (!seen[g]) {
          seen[g] = 1;
          q.push(g);
        }
    }
  }
  return count;
}

// Newell's method, which also works for polygons that are not exactly planar.
Vec3 HalfedgeMesh::face_normal(int f) const {
  std::vector<int> fv = face_vertices(f);
  Vec3 n;
  for (size_t i = 0; i < fv.size(); ++i) {
    Vec3 a = vertices_[fv[i]].position, b = vertices_[fv[(i + 1) % fv.size()]].position;
    n += Vec3((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
  }
  double len = length(n);
  return len > 0 ? n / len : Vec3(0.0);
}

double HalfedgeMesh::angle_between_faces(int a, int b) const {
  return degrees(std::acos(clamp(dot(face_normal(a), face_normal(b)), -1, 1)));
}

std::vector<int> HalfedgeMesh::grow_region(int seed, double max_angle) const {
  std::vector<int> region;
  if (seed < 0 || seed >= int(faces_.size())) return region;
  std::vector<char> in(faces_.size(), 0);
  std::queue<int> q;
  q.push(seed);
  in[seed] = 1;
  while (!q.empty()) {
    int f = q.front();
    q.pop();
    region.push_back(f);
    int h = faces_[f].halfedge;
    do {
      int t = halfedges_[h].twin;
      if (t >= 0) {
        int g = halfedges_[t].face;
        if (!in[g] && angle_between_faces(f, g) <= max_angle) {
          in[g] = 1;
          q.push(g);
        }
      }
      h = halfedges_[h].next;
    } while (h != faces_[f].halfedge);
  }
  return region;
}

TopologyReport analyze(const HalfedgeMesh& m) {
  TopologyReport r;
  // Same test as vertex_is_manifold, with the half-edges leaving each vertex counted in one pass
  // instead of one scan per vertex.
  std::vector<int> leaving(m.vertices().size(), 0);
  for (const HalfedgeMesh::Halfedge& h : m.halfedges()) ++leaving[h.origin];
  for (size_t v = 0; v < m.vertices().size(); ++v) {
    if (m.vertices()[v].halfedge < 0) {
      ++r.isolated_vertices;
      continue;
    }
    ++r.vertices;
    if (int(m.outgoing(int(v)).size()) != leaving[v]) ++r.non_manifold_vertices;
  }
  r.edges = m.num_edges();
  r.faces = int(m.faces().size());
  r.boundary_loops = int(m.boundary_loops().size());
  r.components = m.connected_components();
  r.euler = m.euler_characteristic();
  r.closed = m.is_closed();
  if (r.closed && r.components == 1 && r.non_manifold_vertices == 0) r.genus = (2 - r.euler) / 2;
  return r;
}

std::string to_string(const TopologyReport& r) {
  std::ostringstream s;
  s << "vertices " << r.vertices << ", edges " << r.edges << ", faces " << r.faces << "\n"
    << "Euler characteristic " << r.euler << ", components " << r.components << ", boundary loops "
    << r.boundary_loops << "\n"
    << (r.closed ? "closed (watertight)" : "open") << ", non-manifold vertices " << r.non_manifold_vertices
    << ", isolated vertices " << r.isolated_vertices;
  if (r.genus >= 0) s << ", genus " << r.genus;
  return s.str();
}

// ------------------------------------------------------------------- triangle-neighbor structure

TriangleNeighbors TriangleNeighbors::build(const Mesh& mesh) {
  TriangleNeighbors m;
  m.tri = mesh.triangles;
  m.nbr.assign(m.tri.size(), {});
  m.vertex_edge.assign(mesh.positions.size(), {});
  // Directed edge (a, b) -> the edge of the triangle that runs from a to b.
  std::map<std::pair<uint32_t, uint32_t>, Edge> directed;
  for (int t = 0; t < int(m.tri.size()); ++t)
    for (int k = 0; k < 3; ++k) {
      auto key = std::make_pair(m.tri[size_t(t)][size_t(k)], m.tri[size_t(t)][size_t((k + 1) % 3)]);
      if (directed.count(key)) throw std::runtime_error("an edge is traversed twice in the same direction");
      directed[key] = {t, k};
    }
  for (int t = 0; t < int(m.tri.size()); ++t)
    for (int k = 0; k < 3; ++k) {
      auto it = directed.find({m.tri[size_t(t)][size_t((k + 1) % 3)], m.tri[size_t(t)][size_t(k)]});
      if (it != directed.end()) m.nbr[size_t(t)][size_t(k)] = it->second;
    }
  // Any edge leaving each vertex, replaced on the boundary by the one whose triangle has no neighbor
  // across the edge that arrives at the vertex, where the walk around it starts.
  for (int t = 0; t < int(m.tri.size()); ++t)
    for (int k = 0; k < 3; ++k) {
      Edge& e = m.vertex_edge[m.tri[size_t(t)][size_t(k)]];
      bool starts_boundary = m.nbr[size_t(t)][size_t((k + 2) % 3)].t < 0;
      if (e.t < 0 || starts_boundary) e = {t, k};
    }
  return m;
}

std::vector<int> TriangleNeighbors::triangles_of_vertex(int v) const {
  std::vector<int> out;
  Edge start = vertex_edge[size_t(v)];
  if (start.t < 0) return out;
  Edge e = start;
  do {
    out.push_back(e.t);
    e = nbr[size_t(e.t)][size_t(e.i)];
    if (e.t < 0) break;  // the boundary ends the fan
    e.i = (e.i + 1) % 3;
  } while (e.t != start.t);
  return out;
}

// ------------------------------------------------------------------------ winged-edge structure

WingedEdgeMesh WingedEdgeMesh::build(const PolyMesh& mesh) {
  WingedEdgeMesh m;
  m.vertex_edge_.assign(mesh.positions.size(), -1);
  m.face_edge_.assign(mesh.faces.size(), -1);
  std::map<std::pair<uint32_t, uint32_t>, int> id;  // undirected edge -> index
  // The edge of each corner of each face, the one from that corner to the next.
  std::vector<std::vector<int>> corner_edge(mesh.faces.size());
  for (int f = 0; f < int(mesh.faces.size()); ++f) {
    const auto& face = mesh.faces[size_t(f)];
    for (size_t k = 0; k < face.size(); ++k) {
      uint32_t a = face[k], b = face[(k + 1) % face.size()];
      auto key = std::make_pair(std::min(a, b), std::max(a, b));
      auto it = id.find(key);
      int e;
      if (it == id.end()) {
        e = int(m.edges_.size());
        id[key] = e;
        m.edges_.push_back({int(a), int(b), f});
      } else {
        e = it->second;
        Edge& ed = m.edges_[size_t(e)];
        if (ed.right >= 0 || ed.tail != int(b)) throw std::runtime_error("edge with more than two faces or bad orientation");
        ed.right = f;
      }
      corner_edge[size_t(f)].push_back(e);
      m.vertex_edge_[a] = e;
    }
    m.face_edge_[size_t(f)] = corner_edge[size_t(f)][0];
  }
  for (const Edge& e : m.edges_)
    if (e.right < 0) throw std::runtime_error("the winged-edge structure needs a closed mesh");
  for (int f = 0; f < int(mesh.faces.size()); ++f) {
    const auto& ce = corner_edge[size_t(f)];
    size_t n = ce.size();
    for (size_t k = 0; k < n; ++k) {
      Edge& e = m.edges_[size_t(ce[k])];
      int next = ce[(k + 1) % n], prev = ce[(k + n - 1) % n];
      if (e.left == f)
        e.lnext = next, e.lprev = prev;
      else
        e.rnext = next, e.rprev = prev;
    }
  }
  return m;
}

std::vector<int> WingedEdgeMesh::edges_of_vertex(int v) const {
  std::vector<int> out;
  int start = vertex_edge_[size_t(v)], e = start;
  if (e < 0) return out;
  do {
    out.push_back(e);
    e = edges_[size_t(e)].tail == v ? edges_[size_t(e)].lprev : edges_[size_t(e)].rprev;
  } while (e != start);
  return out;
}

std::vector<int> WingedEdgeMesh::edges_of_face(int f) const {
  std::vector<int> out;
  int start = face_edge_[size_t(f)], e = start;
  do {
    out.push_back(e);
    e = edges_[size_t(e)].left == f ? edges_[size_t(e)].lnext : edges_[size_t(e)].rnext;
  } while (e != start);
  return out;
}

}  // namespace cg

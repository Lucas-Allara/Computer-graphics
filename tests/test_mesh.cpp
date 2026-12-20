// Meshes, file formats, the half-edge structure and the triangle-neighbor and
// winged-edge structures (FCG 12.1.4).
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <set>
#include <string>

#include "cg/halfedge.h"
#include "cg/mesh.h"
#include "check.h"

using namespace cg;

static const std::string kTmp = "/tmp/cg_test_mesh";

static PolyMesh cube_quads() {
  PolyMesh m;
  for (int i = 0; i < 8; ++i) m.positions.push_back({double(i & 1), double((i >> 1) & 1), double((i >> 2) & 1)});
  m.faces = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
  return m;
}

static void cube_topology() {
  HalfedgeMesh h = HalfedgeMesh::build(cube_quads());
  TopologyReport r = analyze(h);
  CHECK(r.vertices == 8 && r.edges == 12 && r.faces == 6);
  CHECK(r.euler == 2 && r.closed && r.genus == 0 && r.non_manifold_vertices == 0);
  for (int v = 0; v < 8; ++v) CHECK(h.vertex_neighbors(v).size() == 3);
  for (int f = 0; f < 6; ++f) CHECK(h.face_neighbors(f).size() == 4);
  CHECK(h.adjacent(0, 1) && !h.adjacent(0, 7));
  // Outward normals, since the faces are counter-clockwise from outside.
  for (int f = 0; f < 6; ++f) {
    Vec3 c;
    for (int v : h.face_vertices(f)) c += h.vertices()[v].position;
    c = c / 4.0 - Vec3(0.5);
    CHECK(dot(h.face_normal(f), c) > 0);
  }
}

static void primitives_topology() {
  // The seams of the parametrizations repeat vertices, which weld removes.
  TopologyReport s = analyze(HalfedgeMesh::build(weld(make_uv_sphere(24, 12))));
  CHECK(s.closed && s.euler == 2 && s.genus == 0 && s.non_manifold_vertices == 0);
  TopologyReport t = analyze(HalfedgeMesh::build(weld(make_torus(1, 0.3, 24, 12))));
  CHECK(t.closed && t.euler == 0 && t.genus == 1);
  TopologyReport p = analyze(HalfedgeMesh::build(weld(make_plane(1, 4))));
  CHECK(!p.closed && p.boundary_loops == 1 && p.euler == 1);
  HalfedgeMesh plane = HalfedgeMesh::build(weld(make_plane(1, 4)));
  CHECK(plane.boundary_loops()[0].size() == 16);
  // An interior vertex of the triangulated grid has six neighbors, a corner two or three.
  std::set<size_t> valences;
  for (size_t v = 0; v < plane.vertices().size(); ++v) valences.insert(plane.vertex_neighbors(int(v)).size());
  CHECK(valences.count(6) && valences.count(2) && valences.count(3));
  // Vertex normals of the sphere point away from its center.
  Mesh sphere = make_uv_sphere(32, 16);
  compute_vertex_normals(sphere);
  std::vector<char> used(sphere.positions.size(), 0);
  for (const auto& tri : sphere.triangles)
    for (uint32_t i : tri) used[i] = 1;
  double worst = 1;
  for (size_t i = 0; i < sphere.positions.size(); ++i)
    if (used[i]) worst = std::min(worst, dot(sphere.normals[i], normalize(sphere.positions[i])));
  CHECK(worst > 0.99);
}

static void orientation_and_manifoldness() {
  PolyMesh m = cube_quads();
  std::reverse(m.faces[2].begin(), m.faces[2].end());
  std::reverse(m.faces[5].begin(), m.faces[5].end());
  bool threw = false;
  try {
    HalfedgeMesh::build(m);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);  // inconsistent orientation
  CHECK(orient_consistently(m.faces) == 2);
  CHECK(analyze(HalfedgeMesh::build(m)).closed);
  // A Moebius strip cannot be oriented.
  std::vector<std::vector<uint32_t>> moebius;
  int n = 6;
  for (int i = 0; i < n; ++i) {
    uint32_t a = 2 * i, b = 2 * i + 1, c = 2 * ((i + 1) % n), d = 2 * ((i + 1) % n) + 1;
    if (i == n - 1) std::swap(c, d);
    moebius.push_back({a, c, d, b});
  }
  CHECK(orient_consistently(moebius) == -1);
  // Two tetrahedra sharing a vertex make it non-manifold.
  PolyMesh bow;
  bow.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
  bow.faces = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}, {0, 5, 4}, {0, 4, 6}, {0, 6, 5}, {4, 5, 6}};
  TopologyReport r = analyze(HalfedgeMesh::build(bow));
  CHECK(r.non_manifold_vertices == 1 && r.components == 2 && r.closed && r.genus == -1);
  // Three faces on one edge cannot be represented.
  PolyMesh fin;
  fin.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}};
  fin.faces = {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}};
  threw = false;
  try {
    HalfedgeMesh::build(fin);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}

static void region_growing() {
  Mesh cube = triangulate(cube_quads());
  HalfedgeMesh h = HalfedgeMesh::build(to_poly(cube));
  CHECK(h.grow_region(0, 10).size() == 2);   // the two triangles of one face
  CHECK(h.grow_region(0, 90).size() == 12);  // every face
  CHECK(h.grow_region(-1, 90).empty());
  // Each face is compared with its neighbor, not with the seed, so a smooth sphere is reached
  // whole even though its far side faces the opposite way.
  HalfedgeMesh s = HalfedgeMesh::build(weld(make_uv_sphere(48, 24)));
  auto all = s.grow_region(0, 20);
  CHECK(all.size() == s.faces().size());
  std::set<int> unique(all.begin(), all.end());
  CHECK(unique.size() == all.size());
  // On the equator the two triangles of a quad are coplanar and the next faces differ by 7.5
  // degrees, so the region is that quad below the threshold and the whole sphere above it.
  int seed = int(s.faces().size() / 2);
  CHECK(s.grow_region(seed, 4).size() == 2);
  CHECK(s.grow_region(seed, 8).size() == s.faces().size());
}

static void file_formats() {
  Mesh m = make_torus(1, 0.4, 12, 8);
  save_obj(m, kTmp + ".obj");
  Mesh a = load_obj(kTmp + ".obj");
  CHECK(a.positions.size() == m.positions.size() && a.triangles.size() == m.triangles.size());
  // Loading numbers the vertices in the order the faces reach them, so corners are compared.
  double err = 0;
  for (size_t t = 0; t < m.triangles.size(); ++t)
    for (int k = 0; k < 3; ++k) {
      err = std::max(err, length(a.positions[a.triangles[t][k]] - m.positions[m.triangles[t][k]]));
      err = std::max(err, length(a.uvs[a.triangles[t][k]] - m.uvs[m.triangles[t][k]]));
    }
  CHECK(err < 1e-7);
  PolyMesh c = cube_quads();
  save_off(c, kTmp + ".off");
  PolyMesh b = load_off(kTmp + ".off");
  CHECK(b.faces == c.faces && b.positions.size() == 8);
  save_obj(c, kTmp + "_poly.obj");
  CHECK(load_obj_polygons(kTmp + "_poly.obj").faces == c.faces);
  save_stl(m, kTmp + ".stl");
  Mesh s = load_stl(kTmp + ".stl");
  // STL loses the seams, so the welded vertex count is that of the closed torus.
  CHECK(s.triangles.size() == m.triangles.size() && s.positions.size() == 12 * 8);
  for (const char* ext : {".obj", ".off", "_poly.obj", ".stl"}) std::remove((kTmp + ext).c_str());
}

static void silhouettes_and_creases() {
  // FCG 10.3.1 on the unit cube seen from far along +z. The silhouette is the border of the face at
  // z = 1, where that face looks to the eye and its neighbors do not, and with a crease angle of
  // 60 degrees all 12 edges of the cube are creases while the diagonals of the faces are not.
  Mesh cube = triangulate(cube_quads());
  auto edges = [&](double crease_cos) {
    std::vector<uint32_t> l = feature_edges(cube, {0.5, 0.5, 10}, crease_cos);
    std::set<std::pair<uint32_t, uint32_t>> s;
    for (size_t i = 0; i < l.size(); i += 2) s.insert({std::min(l[i], l[i + 1]), std::max(l[i], l[i + 1])});
    CHECK(s.size() * 2 == l.size());
    return s;
  };
  std::set<std::pair<uint32_t, uint32_t>> front = {{4, 5}, {5, 7}, {6, 7}, {4, 6}};
  CHECK(edges(-2) == front);
  auto all = edges(std::cos(radians(60)));
  CHECK(all.size() == 12);
  for (const auto& [a, b] : all) {
    Vec3 d = cube.positions[a] - cube.positions[b];
    CHECK(std::fabs(length(d) - 1) < 1e-15);  // an edge of the cube, not a diagonal
  }
  // With every vertex repeated per triangle no edge has two triangles, and nothing is drawn.
  CHECK(feature_edges(unweld(cube), {0.5, 0.5, 10}, 0.5).empty());
}

static void neighbor_structures() {
  // Triangle-neighbor structure on a closed torus and on an open grid.
  for (const Mesh& m : {triangulate(weld(make_torus(1, 0.3, 24, 12))), triangulate(weld(make_plane(1, 4)))}) {
    TriangleNeighbors tn = TriangleNeighbors::build(m);
    // The invariant of the book, and the shared edge runs the other way in the neighbor.
    bool invariant = true;
    for (int t = 0; t < int(m.triangles.size()); ++t)
      for (int k = 0; k < 3; ++k) {
        auto e = tn.nbr[size_t(t)][size_t(k)];
        if (e.t < 0) continue;
        auto back = tn.nbr[size_t(e.t)][size_t(e.i)];
        invariant = invariant && back.t == t && back.i == k;
        invariant = invariant && tn.tri[size_t(e.t)][size_t(e.i)] == tn.tri[size_t(t)][size_t((k + 1) % 3)] &&
                    tn.tri[size_t(e.t)][size_t((e.i + 1) % 3)] == tn.tri[size_t(t)][size_t(k)];
      }
    CHECK(invariant);
    // The walk around each vertex finds each of its triangles once, and consecutive ones share an
    // edge, including the vertices on the boundary of the grid.
    std::vector<std::vector<int>> incident(m.positions.size());
    for (int t = 0; t < int(m.triangles.size()); ++t)
      for (uint32_t v : m.triangles[size_t(t)]) incident[v].push_back(t);
    bool fans = true, adjacent = true;
    for (int v = 0; v < int(m.positions.size()); ++v) {
      auto f = tn.triangles_of_vertex(v);
      for (size_t i = 0; i + 1 < f.size(); ++i) {
        bool shares = false;
        for (const auto& e : tn.nbr[size_t(f[i])]) shares = shares || e.t == f[i + 1];
        adjacent = adjacent && shares;
      }
      std::sort(f.begin(), f.end());
      fans = fans && f == incident[size_t(v)];
    }
    CHECK(fans && adjacent);
  }
  CHECK(TriangleNeighbors::build(triangulate(weld(make_torus(1, 0.3, 24, 12)))).triangles_of_vertex(5).size() == 6);

  // Winged-edge structure on the cube of quads and on the torus, against the half-edge structure.
  for (const PolyMesh& pm : {cube_quads(), weld(make_torus(1, 0.3, 16, 8))}) {
    WingedEdgeMesh we = WingedEdgeMesh::build(pm);
    HalfedgeMesh he = HalfedgeMesh::build(pm);
    CHECK(we.edges().size() == he.halfedges().size() / 2);
    bool rings = true, faces = true;
    for (int v = 0; v < int(pm.positions.size()); ++v) {
      std::vector<int> others, ring = he.vertex_neighbors(v);
      for (int e : we.edges_of_vertex(v)) {
        const auto& ed = we.edges()[size_t(e)];
        rings = rings && (ed.tail == v || ed.head == v);
        others.push_back(ed.tail == v ? ed.head : ed.tail);
      }
      std::sort(others.begin(), others.end());
      std::sort(ring.begin(), ring.end());
      rings = rings && others == ring;
    }
    // The edges of a face in the order of its vertices, edge k joining vertices k and k + 1.
    for (int f = 0; f < int(pm.faces.size()); ++f) {
      const auto& face = pm.faces[size_t(f)];
      auto es = we.edges_of_face(f);
      faces = faces && es.size() == face.size();
      for (size_t k = 0; k < es.size() && faces; ++k) {
        const auto& ed = we.edges()[size_t(es[k])];
        int a = int(face[k]), b = int(face[(k + 1) % face.size()]);
        faces = (ed.tail == a && ed.head == b && ed.left == f) || (ed.tail == b && ed.head == a && ed.right == f);
      }
    }
    CHECK(rings && faces);
  }
  CHECK(WingedEdgeMesh::build(cube_quads()).edges_of_vertex(0).size() == 3);
  bool open_throws = false;
  try {
    WingedEdgeMesh::build(weld(make_plane(1, 2)));
  } catch (const std::runtime_error&) {
    open_throws = true;
  }
  CHECK(open_throws);
}

int main() {
  cube_topology();
  primitives_topology();
  orientation_and_manifoldness();
  region_growing();
  file_formats();
  silhouettes_and_creases();
  neighbor_structures();
  return check::summary("mesh");
}

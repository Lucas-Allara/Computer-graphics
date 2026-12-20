// Half-edge structure and topology of polygon meshes (FCG 12.1), and the triangle-neighbor
// and winged-edge structures of FCG 12.1.4.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "cg/math.h"
#include "cg/mesh.h"

namespace cg {

// Reorients the faces so that every edge shared by two faces is traversed in opposite directions,
// by a breadth-first search over each connected component that flips the faces that disagree with
// a visited neighbor. Returns the number of flipped faces, or -1 when the surface is not orientable
// (or an edge has more than two faces).
int orient_consistently(std::vector<std::vector<uint32_t>>& faces);

class HalfedgeMesh {
 public:
  struct Halfedge {
    int origin = -1;  // vertex where it starts
    int face = -1;
    int next = -1, prev = -1;
    int twin = -1;  // -1 on the boundary
  };
  struct Vertex {
    Vec3 position;
    int halfedge = -1;  // one outgoing half-edge, a boundary one if the vertex is on the boundary
  };
  struct Face {
    int halfedge = -1;
  };

  // Throws if an edge has more than two faces or two faces traverse it in the same direction.
  static HalfedgeMesh build(const PolyMesh& mesh);

  const std::vector<Vertex>& vertices() const { return vertices_; }
  const std::vector<Halfedge>& halfedges() const { return halfedges_; }
  const std::vector<Face>& faces() const { return faces_; }
  int num_edges() const { return num_edges_; }

  // Traversals. Each one walks the next, prev and twin pointers and never searches.
  std::vector<int> face_vertices(int f) const;
  std::vector<int> face_neighbors(int f) const;
  std::vector<int> vertex_neighbors(int v) const;  // one-ring, in order around the vertex
  std::vector<int> vertex_faces(int v) const;
  std::vector<int> outgoing(int v) const;
  bool adjacent(int a, int b) const;

  // Each boundary loop as its list of vertices.
  std::vector<std::vector<int>> boundary_loops() const;
  bool is_closed() const;
  // A vertex is manifold when its faces form a single fan, which the walk around it reaches whole.
  bool vertex_is_manifold(int v) const;
  int euler_characteristic() const;
  int connected_components() const;

  Vec3 face_normal(int f) const;
  // Angle in degrees between the normals of two faces.
  double angle_between_faces(int a, int b) const;
  // Breadth-first growth from the seed across shared edges whose two faces differ in
  // orientation by at most max_angle degrees, each face compared with its neighbor and not with
  // the seed. Returns the faces of the region in the order they were reached.
  std::vector<int> grow_region(int seed, double max_angle_degrees) const;

 private:
  std::vector<Vertex> vertices_;
  std::vector<Halfedge> halfedges_;
  std::vector<Face> faces_;
  int num_edges_ = 0;
};

// Triangle-neighbor structure (FCG 12.1.4), the indexed mesh plus, for edge k of each triangle,
// the one from its vertex k to its vertex k + 1, the edge of the neighboring triangle that shares
// it, stored as (triangle, index of the edge there), and for each vertex one edge that leaves it.
// Knowing the edge through which a walk enters a triangle tells which one leaves it, so the
// triangles around a vertex follow without searching, and t.nbr[j].t.nbr[t.nbr[j].i].t == t. On the
// boundary the neighbor is t = -1, and a boundary vertex keeps the edge of the triangle where the
// walk around it has to start.
struct TriangleNeighbors {
  struct Edge {
    int t = -1, i = 0;
  };
  std::vector<std::array<uint32_t, 3>> tri;
  std::vector<std::array<Edge, 3>> nbr;
  std::vector<Edge> vertex_edge;  // t = -1 for a vertex without triangles
  // Throws if an edge has more than two triangles or two of them traverse it the same way.
  static TriangleNeighbors build(const Mesh& mesh);
  // TrianglesOfVertex of the book, {t, i} = t.nbr[i] followed by i = (i + 1) mod 3.
  std::vector<int> triangles_of_vertex(int v) const;
};

// Winged-edge structure (FCG 12.1.4) of a closed polygon mesh. Each edge goes from its tail to its
// head, has the face where it runs counter-clockwise on its left and the other face on its right,
// and keeps the previous and next edges counter-clockwise around both faces. Every vertex and face
// keeps one of its edges. The traversals check which way the edge points before moving on, the
// check that the half-edge structure removes.
class WingedEdgeMesh {
 public:
  struct Edge {
    int tail, head, left = -1, right = -1;
    int lprev = -1, lnext = -1, rprev = -1, rnext = -1;
  };
  // Throws if the mesh has a boundary edge, an edge with more than two faces or two faces that
  // traverse an edge the same way.
  static WingedEdgeMesh build(const PolyMesh& mesh);
  const std::vector<Edge>& edges() const { return edges_; }
  std::vector<int> edges_of_vertex(int v) const;
  std::vector<int> edges_of_face(int f) const;

 private:
  std::vector<Edge> edges_;
  std::vector<int> vertex_edge_, face_edge_;
};

// Counts and properties of a mesh, which the engine shows for the object of the selection.
struct TopologyReport {
  int vertices = 0, edges = 0, faces = 0;
  int boundary_loops = 0, components = 0, euler = 0;
  int non_manifold_vertices = 0, isolated_vertices = 0;
  bool closed = false;
  int genus = -1;  // only for a closed, connected, manifold surface
};
TopologyReport analyze(const HalfedgeMesh& mesh);
std::string to_string(const TopologyReport& r);

}  // namespace cg

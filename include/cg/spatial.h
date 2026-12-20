// Spatial data structures of FCG 12.3 to 12.5, the uniform grid and the axis-aligned BSP tree that
// speed up ray tracing next to the bounding volume hierarchy, the BSP tree that orders polygons
// back to front for any viewpoint, and the indexing of tiled arrays.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cg/mesh.h"
#include "cg/raytrace.h"

namespace cg {

// Uniform spatial subdivision (FCG 12.3.3). The bounding box of the mesh is cut into equal cells,
// each with the list of triangles whose bounding box overlaps it, and a ray walks through the cells
// it pierces in order, stepping to the neighbor across whichever of the next x, y or z boundaries
// comes first. The times of those boundaries grow by a constant step per axis, which makes the walk
// incremental. A hit found in a cell may lie past it, and the walk stops once the closest hit found
// lies before the end of the current cell, which amounts to the book's restriction of each test to
// the cell and saves testing a triangle again in the next one.
class UniformGrid {
 public:
  using Hit = Bvh::Hit;
  using Stats = Bvh::Stats;  // box_tests counts the cells visited
  // About density cells per triangle, as close to cubes as the box allows.
  explicit UniformGrid(const Mesh& mesh, double density = 1.0);
  bool intersect(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats = nullptr) const;
  // The cells (i, j, k) the ray goes through between tmin and tmax, in order.
  std::vector<std::array<int, 3>> cells_along(const Ray& r, double tmin, double tmax) const;
  std::array<int, 3> resolution() const { return n_; }
  size_t reference_count() const { return items_.size(); }

 private:
  // Calls visit(cell, t at which the ray leaves it) on each cell in order until it returns true.
  template <class F>
  void walk(const Ray& r, double tmin, double tmax, F&& visit) const;
  std::vector<Vec3> positions_;
  std::vector<std::array<uint32_t, 3>> triangles_;
  Aabb box_;
  Vec3 size_;  // of a cell
  std::array<int, 3> n_{{1, 1, 1}};
  std::vector<uint32_t> start_, items_;  // triangles of cell c in items_[start_[c], start_[c + 1])
};

// Axis-aligned binary space partitioning tree (FCG 12.3.4), a kd-tree. Every inner node cuts its box
// in half along its longest axis with the plane x[axis] = D, and a triangle goes to every side its
// bounding box reaches. A ray is pushed through the four cases of the book, with p = a + t0 b the
// point where it enters the node. If p is before the plane and the ray moves away from it, or it
// reaches the plane after t1, only the near side is visited; otherwise the near side gets [t0, t]
// and, if nothing was hit there, the far side gets [t, t1], with t the time at the plane.
class KdTree {
 public:
  using Hit = Bvh::Hit;
  using Stats = Bvh::Stats;  // box_tests counts the nodes visited
  // A node becomes a leaf with at most leaf_size triangles, at max_depth, or when its children would
  // hold more than 1.5 times its triangles. max_depth <= 0 takes 8 + 1.3 log2(triangles).
  explicit KdTree(const Mesh& mesh, int max_depth = 0, int leaf_size = 4);
  bool intersect(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats = nullptr) const;
  size_t node_count() const { return nodes_.size(); }
  size_t reference_count() const { return items_.size(); }

 private:
  struct Node {
    int axis = -1;  // -1 in a leaf
    double d = 0;
    int left = -1, right = -1;  // -1 for an empty side
    int first = 0, count = 0;   // triangles of a leaf in items_
  };
  int build(std::vector<uint32_t>& tris, const Aabb& box, int depth);
  bool hit_node(int id, const Ray& r, double t0, double t1, double tmin, Hit& hit, double& best, bool& found,
                Stats* stats) const;
  std::vector<Vec3> positions_;
  std::vector<std::array<uint32_t, 3>> triangles_;
  std::vector<Aabb> tri_box_;
  std::vector<Node> nodes_;
  std::vector<uint32_t> items_;
  Aabb box_;
  int max_depth_, leaf_size_;
};

// BSP tree for visibility (FCG 12.4). Each node holds a triangle and its plane f(p) = n . (p - a),
// with n the unit normal, the triangles with f <= 0 at their three vertices go to the minus side and
// those with f >= 0 to the plus side, and a triangle that crosses the plane is cut into the three
// triangles (a, b, A), (b, B, A) and (A, B, c), with c the vertex alone on its side and A and B the
// points where the edges ac and bc meet the plane, which keeps the orientation of the original.
// Values of f within eps of zero are set to zero first, so that a vertex on the plane does not
// leave slivers. Triangles are inserted in the order of the mesh, the first one is the root.
class VisibilityBsp {
 public:
  explicit VisibilityBsp(const Mesh& mesh, double eps = 1e-9);
  // The triangles after cutting, three vertices each, with the input triangle each comes from.
  const Mesh& mesh() const { return mesh_; }
  const std::vector<uint32_t>& source() const { return source_; }
  // The triangles of mesh() in back to front order seen from eye. On the minus side of a node's
  // plane the plus subtree is drawn first, then the node's triangle and then the minus subtree, and
  // the other way around on the plus side.
  std::vector<uint32_t> back_to_front(Vec3 eye) const;
  // How many triangles the cuts added.
  size_t cut_count() const { return mesh_.triangles.size() - inserted_; }

 private:
  struct Node {
    std::array<Vec3, 3> v;
    uint32_t src;
    Vec3 n;  // unit normal of the plane
    int minus = -1, plus = -1;
  };
  void add(std::array<Vec3, 3> v, uint32_t src);
  std::vector<Node> nodes_;
  Mesh mesh_;
  std::vector<uint32_t> source_;
  size_t inserted_ = 0;
  double eps_;
};

// One-level tiling of a 2D array (FCG 12.5.1). The array is padded to multiples of the tile size n,
// the n x n tiles are stored row after row, and each tile is a small row-major array, so that
// index(x, y) = n^2 (Bx (y / n) + x / n) + (y mod n) n + (x mod n), with Bx = Nx / n the tiles in a
// row. The index splits as Fx(x) + Fy(y), and both terms are tabulated.
class TiledIndex2D {
 public:
  TiledIndex2D(int nx, int ny, int n);
  size_t operator()(int x, int y) const { return fx_[size_t(x)] + fy_[size_t(y)]; }
  size_t size() const { return size_; }  // with the padding

 private:
  std::vector<size_t> fx_, fy_;
  size_t size_;
};

// Two-level tiling of a 3D array (FCG 12.5.2), m x m x m macrobricks of n x n x n bricks, with z
// changing fastest inside a brick, then the bricks inside a macrobrick and then the macrobricks.
// The array is padded to multiples of n m, and index(x, y, z) = Fx(x) + Fy(y) + Fz(z) with tables.
class TiledIndex3D {
 public:
  TiledIndex3D(int nx, int ny, int nz, int n, int m);
  size_t operator()(int x, int y, int z) const { return fx_[size_t(x)] + fy_[size_t(y)] + fz_[size_t(z)]; }
  size_t size() const { return size_; }

 private:
  std::vector<size_t> fx_, fy_, fz_;
  size_t size_;
};

}  // namespace cg

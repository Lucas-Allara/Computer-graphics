#include "cg/spatial.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace cg {

namespace {

// Times at which the ray enters and leaves the box, restricted to [tmin, tmax].
bool clip(const Aabb& box, const Ray& r, double tmin, double tmax, double& t0, double& t1) {
  t0 = tmin, t1 = tmax;
  for (int a = 0; a < 3; ++a) {
    double d = r.direction[a], o = r.origin[a];
    if (d == 0) {
      if (o < box.lo[a] || o > box.hi[a]) return false;
      continue;
    }
    double ta = (box.lo[a] - o) / d, tb = (box.hi[a] - o) / d;
    if (ta > tb) std::swap(ta, tb);
    t0 = std::max(t0, ta), t1 = std::min(t1, tb);
    if (t1 < t0) return false;
  }
  return true;
}

bool hit_triangle(const std::vector<Vec3>& p, const std::array<uint32_t, 3>& tri, uint32_t id, const Ray& r,
                  double tmin, double tmax, Bvh::Hit& hit) {
  double t, b, g;
  if (!intersect_triangle(r, p[tri[0]], p[tri[1]], p[tri[2]], tmin, tmax, t, b, g)) return false;
  hit = {t, id, b, g};
  return true;
}

}  // namespace

// ------------------------------------------------------------------------------ uniform grid

UniformGrid::UniformGrid(const Mesh& mesh, double density) : positions_(mesh.positions), triangles_(mesh.triangles) {
  for (const auto& t : triangles_)
    for (uint32_t v : t) box_.expand(positions_[v]);
  if (triangles_.empty()) box_ = {Vec3(0.0), Vec3(1.0)};
  Vec3 ext = box_.hi - box_.lo;
  double longest = std::max({ext.x, ext.y, ext.z, 1e-12});
  // A little padding keeps the vertices on the faces of the box inside the cells.
  box_.lo = box_.lo - Vec3(1e-9 * longest), box_.hi = box_.hi + Vec3(1e-9 * longest);
  ext = box_.hi - box_.lo;
  // k cells per unit of length give k^3 V cells, so k = (density N / V)^(1/3). A flat box would
  // make k huge, and its thin sides count as a thousandth of the longest one.
  Vec3 e = max(ext, Vec3(1e-3 * longest));
  double k = std::cbrt(density * std::max<double>(1, double(triangles_.size())) / (e.x * e.y * e.z));
  for (int a = 0; a < 3; ++a) n_[size_t(a)] = std::clamp(int(std::lround(ext[a] * k)), 1, 256);
  size_ = Vec3(ext.x / n_[0], ext.y / n_[1], ext.z / n_[2]);

  // Lists of the cells in one array, counting first and filling after.
  size_t cells = size_t(n_[0]) * size_t(n_[1]) * size_t(n_[2]);
  auto cell_range = [&](uint32_t t, std::array<int, 3>& lo, std::array<int, 3>& hi) {
    Aabb b;
    for (uint32_t v : triangles_[t]) b.expand(positions_[v]);
    for (int a = 0; a < 3; ++a) {
      lo[size_t(a)] = std::clamp(int(std::floor((b.lo[a] - box_.lo[a]) / size_[a])), 0, n_[size_t(a)] - 1);
      hi[size_t(a)] = std::clamp(int(std::floor((b.hi[a] - box_.lo[a]) / size_[a])), 0, n_[size_t(a)] - 1);
    }
  };
  auto for_cells = [&](uint32_t t, auto&& f) {
    std::array<int, 3> lo, hi;
    cell_range(t, lo, hi);
    for (int k = lo[2]; k <= hi[2]; ++k)
      for (int j = lo[1]; j <= hi[1]; ++j)
        for (int i = lo[0]; i <= hi[0]; ++i) f(size_t(i) + size_t(n_[0]) * (size_t(j) + size_t(n_[1]) * size_t(k)));
  };
  start_.assign(cells + 1, 0);
  for (uint32_t t = 0; t < triangles_.size(); ++t) for_cells(t, [&](size_t c) { ++start_[c + 1]; });
  for (size_t c = 0; c < cells; ++c) start_[c + 1] += start_[c];
  items_.resize(start_[cells]);
  std::vector<uint32_t> fill(start_.begin(), start_.end() - 1);
  for (uint32_t t = 0; t < triangles_.size(); ++t) for_cells(t, [&](size_t c) { items_[fill[c]++] = t; });
}

template <class F>
void UniformGrid::walk(const Ray& r, double tmin, double tmax, F&& visit) const {
  double t0, t1;
  if (triangles_.empty() || !clip(box_, r, tmin, tmax, t0, t1)) return;
  // The cell of the entry point, and per axis the time of the next boundary and the time between
  // two boundaries, size / |d|.
  std::array<int, 3> i, step;
  double next[3], delta[3];
  for (int a = 0; a < 3; ++a) {
    double p = r.origin[a] + t0 * r.direction[a], d = r.direction[a];
    i[size_t(a)] = std::clamp(int(std::floor((p - box_.lo[a]) / size_[a])), 0, n_[size_t(a)] - 1);
    if (d > 0)
      step[size_t(a)] = 1, next[a] = (box_.lo[a] + (i[size_t(a)] + 1) * size_[a] - r.origin[a]) / d, delta[a] = size_[a] / d;
    else if (d < 0)
      step[size_t(a)] = -1, next[a] = (box_.lo[a] + i[size_t(a)] * size_[a] - r.origin[a]) / d, delta[a] = -size_[a] / d;
    else
      step[size_t(a)] = 0, next[a] = kInfinity, delta[a] = kInfinity;
  }
  while (true) {
    int a = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : (next[1] < next[2] ? 1 : 2);
    if (visit(i, std::min(next[a], t1))) return;
    if (next[a] >= t1) return;
    i[size_t(a)] += step[size_t(a)];
    if (i[size_t(a)] < 0 || i[size_t(a)] >= n_[size_t(a)]) return;
    next[a] += delta[a];
  }
}

bool UniformGrid::intersect(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats) const {
  bool found = false;
  double best = tmax;
  walk(r, tmin, tmax, [&](const std::array<int, 3>& i, double exit) {
    if (stats) ++stats->box_tests;
    size_t c = size_t(i[0]) + size_t(n_[0]) * (size_t(i[1]) + size_t(n_[1]) * size_t(i[2]));
    for (uint32_t k = start_[c]; k < start_[c + 1]; ++k) {
      if (stats) ++stats->triangle_tests;
      Hit h;
      if (hit_triangle(positions_, triangles_[items_[k]], items_[k], r, tmin, best, h)) hit = h, best = h.t, found = true;
    }
    return found && best <= exit;
  });
  return found;
}

std::vector<std::array<int, 3>> UniformGrid::cells_along(const Ray& r, double tmin, double tmax) const {
  std::vector<std::array<int, 3>> out;
  walk(r, tmin, tmax, [&](const std::array<int, 3>& i, double) {
    out.push_back(i);
    return false;
  });
  return out;
}

// ------------------------------------------------------------------------------------ kd-tree

KdTree::KdTree(const Mesh& mesh, int max_depth, int leaf_size)
    : positions_(mesh.positions), triangles_(mesh.triangles), max_depth_(max_depth), leaf_size_(leaf_size) {
  size_t n = triangles_.size();
  tri_box_.resize(n);
  for (size_t t = 0; t < n; ++t) {
    for (uint32_t v : triangles_[t]) tri_box_[t].expand(positions_[v]);
    box_.expand(tri_box_[t]);
  }
  if (max_depth_ <= 0) max_depth_ = int(8 + 1.3 * std::log2(std::max<double>(1, double(n))));
  std::vector<uint32_t> all(n);
  std::iota(all.begin(), all.end(), 0u);
  if (n > 0) build(all, box_, 0);
}

int KdTree::build(std::vector<uint32_t>& tris, const Aabb& box, int depth) {
  int id = int(nodes_.size());
  nodes_.push_back(Node());
  auto leaf = [&] {
    nodes_[size_t(id)].first = int(items_.size());
    nodes_[size_t(id)].count = int(tris.size());
    items_.insert(items_.end(), tris.begin(), tris.end());
    return id;
  };
  if (int(tris.size()) <= leaf_size_ || depth >= max_depth_) return leaf();
  Vec3 ext = box.hi - box.lo;
  int axis = ext.x > ext.y ? (ext.x > ext.z ? 0 : 2) : (ext.y > ext.z ? 1 : 2);
  double d = 0.5 * (box.lo[axis] + box.hi[axis]);
  std::vector<uint32_t> l, r;
  for (uint32_t t : tris) {
    if (tri_box_[t].lo[axis] <= d) l.push_back(t);
    if (tri_box_[t].hi[axis] >= d) r.push_back(t);
  }
  // A cut through many triangles copies them to both sides, and past half again as many references
  // the copies cost more than the cut saves. The bound is a choice of this code, the book leaves
  // the construction open.
  if (double(l.size() + r.size()) > 1.5 * double(tris.size())) return leaf();
  std::vector<uint32_t>().swap(tris);
  Aabb lb = box, rb = box;
  lb.hi[axis] = d, rb.lo[axis] = d;
  int left = l.empty() ? -1 : build(l, lb, depth + 1);
  int right = r.empty() ? -1 : build(r, rb, depth + 1);
  Node& n = nodes_[size_t(id)];
  n.axis = axis, n.d = d, n.left = left, n.right = right;
  return id;
}

// True once the closest hit is known, a hit at or before t1. As in the grid, a hit found in a leaf
// may lie past it and is kept, so the rest of the walk only has to look for closer ones.
bool KdTree::hit_node(int id, const Ray& r, double t0, double t1, double tmin, Hit& hit, double& best, bool& found,
                      Stats* stats) const {
  if (id < 0) return found && best <= t1;
  if (stats) ++stats->box_tests;
  const Node& n = nodes_[size_t(id)];
  if (n.axis < 0) {
    for (int k = n.first; k < n.first + n.count; ++k) {
      if (stats) ++stats->triangle_tests;
      Hit h;
      uint32_t t = items_[size_t(k)];
      if (hit_triangle(positions_, triangles_[t], t, r, tmin, best, h)) hit = h, best = h.t, found = true;
    }
    return found && best <= t1;
  }
  double a = r.origin[n.axis], b = r.direction[n.axis];
  double up = a + t0 * b;
  bool before = up < n.d;
  int near = before ? n.left : n.right, far = before ? n.right : n.left;
  // Cases 1 and 3, the ray moves away from the plane (or along it).
  if (before ? b <= 0 : b >= 0) return hit_node(near, r, t0, t1, tmin, hit, best, found, stats);
  double t = (n.d - a) / b;
  if (t > t1) return hit_node(near, r, t0, t1, tmin, hit, best, found, stats);
  // Cases 2 and 4, the near side up to the plane and then the far side.
  if (hit_node(near, r, t0, t, tmin, hit, best, found, stats)) return true;
  return hit_node(far, r, t, t1, tmin, hit, best, found, stats);
}

bool KdTree::intersect(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats) const {
  double t0, t1;
  if (nodes_.empty() || !clip(box_, r, tmin, tmax, t0, t1)) return false;
  bool found = false;
  double best = tmax;
  hit_node(0, r, t0, t1, tmin, hit, best, found, stats);
  return found;
}

// ------------------------------------------------------------------------ BSP for visibility

namespace {

// The triangle has no area, or a negligible one next to its edges.
bool degenerate(const std::array<Vec3, 3>& v) {
  Vec3 e1 = v[1] - v[0], e2 = v[2] - v[0];
  return length(cross(e1, e2)) <= 1e-12 * length(e1) * length(e2);
}

}  // namespace

VisibilityBsp::VisibilityBsp(const Mesh& mesh, double eps) : eps_(eps) {
  for (uint32_t t = 0; t < mesh.triangles.size(); ++t) {
    const auto& tri = mesh.triangles[t];
    std::array<Vec3, 3> v = {mesh.positions[tri[0]], mesh.positions[tri[1]], mesh.positions[tri[2]]};
    if (degenerate(v)) continue;
    ++inserted_;
    add(v, t);
  }
  for (const Node& n : nodes_) {
    uint32_t base = uint32_t(mesh_.positions.size());
    for (const Vec3& p : n.v) mesh_.positions.push_back(p), mesh_.normals.push_back(n.n);
    mesh_.triangles.push_back({base, base + 1, base + 2});
    source_.push_back(n.src);
  }
}

void VisibilityBsp::add(std::array<Vec3, 3> v, uint32_t src) {
  auto make_node = [&](const std::array<Vec3, 3>& t) {
    Node n;
    n.v = t, n.src = src;
    n.n = normalize(cross(t[1] - t[0], t[2] - t[0]));
    nodes_.push_back(n);
    return int(nodes_.size()) - 1;
  };
  if (nodes_.empty()) {
    make_node(v);
    return;
  }
  // Pending pieces and the node they go down from, a stack instead of the book's recursion.
  std::vector<std::pair<std::array<Vec3, 3>, int>> todo = {{v, 0}};
  while (!todo.empty()) {
    std::array<Vec3, 3> t = todo.back().first;
    int id = todo.back().second;
    todo.pop_back();
    // Into the subtree on one side, or as its root if it is empty.
    auto put = [&](const std::array<Vec3, 3>& piece, bool plus) {
      if (degenerate(piece)) return;
      int child = plus ? nodes_[size_t(id)].plus : nodes_[size_t(id)].minus;
      if (child >= 0) {
        todo.push_back({piece, child});
        return;
      }
      int made = make_node(piece);
      (plus ? nodes_[size_t(id)].plus : nodes_[size_t(id)].minus) = made;
    };
    const Node& n = nodes_[size_t(id)];
    double f[3];
    for (int k = 0; k < 3; ++k) {
      f[k] = dot(n.n, t[size_t(k)] - n.v[0]);
      if (std::fabs(f[k]) < eps_) f[k] = 0;
    }
    if (f[0] <= 0 && f[1] <= 0 && f[2] <= 0) {
      put(t, false);
      continue;
    }
    if (f[0] >= 0 && f[1] >= 0 && f[2] >= 0) {
      put(t, true);
      continue;
    }
    // Rotate the vertices, which keeps the orientation, until c is the one alone on its side.
    Vec3 a = t[0], b = t[1], c = t[2];
    double fa = f[0], fb = f[1], fc = f[2];
    if (fa * fc >= 0) {
      std::swap(fb, fc), std::swap(b, c);
      std::swap(fa, fb), std::swap(a, b);
    } else if (fb * fc >= 0) {
      std::swap(fa, fc), std::swap(a, c);
      std::swap(fa, fb), std::swap(a, b);
    }
    // a + s (c - a) on the plane, n . (a - v0) + s n . (c - a) = 0, gives s = fa / (fa - fc), the
    // book's t = -(n . a + D) / n . (c - a) written with the values of f already at hand.
    Vec3 A = a + (c - a) * (fa / (fa - fc));
    Vec3 B = b + (c - b) * (fb / (fb - fc));
    bool c_plus = fc >= 0;
    put({a, b, A}, !c_plus);
    put({b, B, A}, !c_plus);
    put({A, B, c}, c_plus);
  }
}

std::vector<uint32_t> VisibilityBsp::back_to_front(Vec3 eye) const {
  std::vector<uint32_t> out;
  out.reserve(nodes_.size());
  if (nodes_.empty()) return out;
  // In-order walk with a stack, a node is pushed first to be expanded and then to be drawn.
  std::vector<std::pair<int, bool>> stack = {{0, false}};
  while (!stack.empty()) {
    auto [id, draw] = stack.back();
    stack.pop_back();
    if (id < 0) continue;
    if (draw) {
      out.push_back(uint32_t(id));
      continue;
    }
    const Node& n = nodes_[size_t(id)];
    bool eye_minus = dot(n.n, eye - n.v[0]) < 0;
    int first = eye_minus ? n.plus : n.minus, last = eye_minus ? n.minus : n.plus;
    stack.push_back({last, false});
    stack.push_back({id, true});
    stack.push_back({first, false});
  }
  return out;
}

// ----------------------------------------------------------------------------- tiled arrays

TiledIndex2D::TiledIndex2D(int nx, int ny, int n) : fx_(size_t(nx)), fy_(size_t(ny)) {
  size_t px = size_t((nx + n - 1) / n * n), py = size_t((ny + n - 1) / n * n), sn = size_t(n);
  size_ = px * py;
  for (size_t x = 0; x < size_t(nx); ++x) fx_[x] = sn * sn * (x / sn) + x % sn;
  for (size_t y = 0; y < size_t(ny); ++y) fy_[y] = sn * sn * (px / sn) * (y / sn) + (y % sn) * sn;
}

TiledIndex3D::TiledIndex3D(int nx, int ny, int nz, int n, int m) : fx_(size_t(nx)), fy_(size_t(ny)), fz_(size_t(nz)) {
  size_t nm = size_t(n) * size_t(m), sn = size_t(n), sm = size_t(m);
  auto pad = [&](int s) { return (size_t(s) + nm - 1) / nm * nm; };
  size_t px = pad(nx), py = pad(ny), pz = pad(nz);
  size_ = px * py * pz;
  size_t n3 = sn * sn * sn, m3 = sm * sm * sm;
  size_t macro_y = (py / sn) / sm, macro_z = (pz / sn) / sm;  // macrobricks along y and z
  for (size_t x = 0; x < size_t(nx); ++x)
    fx_[x] = ((x / sn) / sm) * n3 * m3 * macro_z * macro_y + ((x / sn) % sm) * n3 * sm * sm + (x % sn) * sn * sn;
  for (size_t y = 0; y < size_t(ny); ++y)
    fy_[y] = ((y / sn) / sm) * n3 * m3 * macro_z + ((y / sn) % sm) * n3 * sm + (y % sn) * sn;
  for (size_t z = 0; z < size_t(nz); ++z) fz_[z] = ((z / sn) / sm) * n3 * m3 + ((z / sn) % sm) * n3 + z % sn;
}

}  // namespace cg

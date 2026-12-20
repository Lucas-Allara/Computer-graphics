// Spatial data structures (FCG 12.3 to 12.5), the uniform grid and the kd-tree against testing every
// triangle, the BSP tree for visibility and the tiled array indices.
#include <algorithm>
#include <set>

#include "cg/mesh.h"
#include "cg/raytrace.h"
#include "cg/spatial.h"
#include "cg/transform.h"
#include "check.h"

using namespace cg;

static void append(Mesh& to, const Mesh& from, const Mat4& model) {
  uint32_t base = uint32_t(to.positions.size());
  for (Vec3 p : from.positions) to.positions.push_back(transform_point(model, p));
  for (auto t : from.triangles) to.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});
}

// A torus, a sphere and a floor, with triangles of very different sizes.
static Mesh test_scene() {
  Mesh m;
  append(m, make_torus(1, 0.3, 48, 24), rotate_x(0.5));
  append(m, make_uv_sphere(32, 16), translate({1.5, 0.8, -0.5}) * scale(Vec3(0.6)));
  append(m, make_plane(3, 6), translate({0, -1, 0}));
  return m;
}

static Vec3 random_unit(Rng& rng) {
  while (true) {
    Vec3 v(2 * rng.uniform() - 1, 2 * rng.uniform() - 1, 2 * rng.uniform() - 1);
    double l = length(v);
    if (l > 0.1 && l <= 1) return v / l;
  }
}

static void grid_and_kdtree() {
  Mesh m = test_scene();
  Bvh bvh(m);
  UniformGrid grid(m, 1.0);
  KdTree kd(m);
  auto res = grid.resolution();
  CHECK(res[0] > 1 && res[1] > 1 && res[2] > 1);
  CHECK(grid.reference_count() >= m.triangles.size() && kd.reference_count() >= m.triangles.size());
  // Random rays from inside and outside the scene, and rays along the axes, whose zero components
  // take the branches for a direction parallel to the planes.
  Rng rng(11);
  std::vector<Ray> rays;
  for (int i = 0; i < 1500; ++i) rays.push_back({Vec3(6 * rng.uniform() - 3, 6 * rng.uniform() - 3, 6 * rng.uniform() - 3), random_unit(rng)});
  for (int i = 0; i < 300; ++i) {
    Vec3 o(4 * rng.uniform() - 2, 4 * rng.uniform() - 2, 4 * rng.uniform() - 2);
    for (Vec3 d : {Vec3(1, 0, 0), Vec3(0, -1, 0), Vec3(0, 0, 1)}) rays.push_back({o - d * 5.0, d});
  }
  int same_grid = 0, same_kd = 0, hits = 0;
  Bvh::Stats sg, sk, sb;
  for (const Ray& r : rays) {
    Bvh::Hit a, g, k;
    bool ha = bvh.intersect_brute_force(r, 0, kInfinity, a, &sb);
    bool hg = grid.intersect(r, 0, kInfinity, g, &sg);
    bool hk = kd.intersect(r, 0, kInfinity, k, &sk);
    hits += ha;
    same_grid += hg == ha && (!ha || std::fabs(a.t - g.t) < 1e-12);
    same_kd += hk == ha && (!ha || std::fabs(a.t - k.t) < 1e-12);
  }
  CHECK(same_grid == int(rays.size()));
  CHECK(same_kd == int(rays.size()));
  CHECK(hits > int(rays.size()) / 3);
  // Both test a small fraction of the triangles.
  CHECK(sg.triangle_tests * 10 < sb.triangle_tests && sk.triangle_tests * 10 < sb.triangle_tests);
  // tmax cuts the walk short, and a ray that starts past every surface finds nothing.
  Ray down{{0.2, 5, 0.1}, {0, -1, 0}};
  Bvh::Hit h;
  CHECK(grid.intersect(down, 0, kInfinity, h) && kd.intersect(down, 0, kInfinity, h));
  CHECK(!grid.intersect(down, 0, 2, h) && !kd.intersect(down, 0, 2, h));
  CHECK(!grid.intersect({{0, -1.5, 0}, {0, -1, 0}}, 0, kInfinity, h));

  // The walk of the book visits face neighbors, one index changing by one at each step, from the
  // cell where the ray enters the grid to the one where it leaves.
  Ray diag{{-4, -3, -2.5}, normalize(Vec3(1, 0.8, 0.6))};
  auto cells = grid.cells_along(diag, 0, kInfinity);
  CHECK(cells.size() > 3);
  bool steps = true;
  for (size_t i = 1; i < cells.size(); ++i) {
    int changed = 0, total = 0;
    for (int a = 0; a < 3; ++a) {
      int d = cells[i][size_t(a)] - cells[i - 1][size_t(a)];
      changed += d != 0, total += std::abs(d);
    }
    steps = steps && changed == 1 && total == 1;
  }
  CHECK(steps);
  // Along x through the middle, every cell of the row in order.
  Ray along{{-10, 0.01, 0.02}, {1, 0, 0}};
  auto row = grid.cells_along(along, 0, kInfinity);
  CHECK(int(row.size()) == res[0]);
  bool in_order = true;
  for (size_t i = 0; i < row.size(); ++i) in_order = in_order && row[i][0] == int(i) && row[i][1] == row[0][1];
  CHECK(in_order);
}

// The three triangles of FCG figure 12.34, each over the next one and under the previous one. Each
// is a wedge in the plane z = 0.3 s, with s the coordinate along it, turned by 120 degrees.
static Mesh cyclic_triangles() {
  Mesh m;
  for (int k = 0; k < 3; ++k) {
    Mat4 turn = rotate_z(radians(120.0 * k));
    for (Vec3 p : {Vec3(-1, 0.1, -0.3), Vec3(1, 0.35, 0.3), Vec3(-1, 0.6, -0.3)}) m.positions.push_back(transform_point(turn, p));
    uint32_t b = uint32_t(3 * k);
    m.triangles.push_back({b, b + 1, b + 2});
  }
  return m;
}

static double area(const Mesh& m, size_t t) {
  const auto& tri = m.triangles[t];
  return 0.5 * length(cross(m.positions[tri[1]] - m.positions[tri[0]], m.positions[tri[2]] - m.positions[tri[0]]));
}

// Rays from the eye through the scene: of any two triangles a ray hits, the closer one has to come
// later in the order. Hits at the same distance, on edges shared by pieces of a cut, are skipped.
static bool order_is_back_to_front(const VisibilityBsp& bsp, Vec3 eye, Rng& rng) {
  const Mesh& m = bsp.mesh();
  auto order = bsp.back_to_front(eye);
  if (order.size() != m.triangles.size()) return false;
  std::vector<size_t> position(order.size());
  for (size_t i = 0; i < order.size(); ++i) position[order[i]] = i;
  for (int k = 0; k < 2000; ++k) {
    Vec3 target(2.4 * rng.uniform() - 1.2, 2.4 * rng.uniform() - 1.2, 2.4 * rng.uniform() - 1.2);
    Ray r{eye, normalize(target - eye)};
    std::vector<std::pair<double, size_t>> hits;
    for (size_t t = 0; t < m.triangles.size(); ++t) {
      const auto& tri = m.triangles[t];
      double tt, b, g;
      if (intersect_triangle(r, m.positions[tri[0]], m.positions[tri[1]], m.positions[tri[2]], 0, kInfinity, tt, b, g))
        hits.push_back({tt, t});
    }
    std::sort(hits.begin(), hits.end());
    for (size_t i = 0; i < hits.size(); ++i)
      for (size_t j = i + 1; j < hits.size(); ++j)
        if (hits[j].first - hits[i].first > 1e-9 && position[hits[i].second] < position[hits[j].second]) return false;
  }
  return true;
}

static void visibility_bsp() {
  Mesh cyc = cyclic_triangles();
  VisibilityBsp bsp(cyc);
  // No order of the three whole triangles is right from above, so at least one has to be cut.
  CHECK(bsp.cut_count() > 0);
  Rng rng(5);
  bool ordered = true;
  for (Vec3 eye : {Vec3(0, 0, 5), Vec3(0.5, -0.3, 4), Vec3(0, 0, -5), Vec3(3, 2, 1)})
    ordered = ordered && order_is_back_to_front(bsp, eye, rng);
  CHECK(ordered);

  // Thirty random triangles that cross each other's planes many times.
  Mesh soup;
  for (int i = 0; i < 30; ++i) {
    Vec3 c(2 * rng.uniform() - 1, 2 * rng.uniform() - 1, 2 * rng.uniform() - 1);
    for (int k = 0; k < 3; ++k) soup.positions.push_back(c + random_unit(rng) * 0.6);
    soup.triangles.push_back({uint32_t(3 * i), uint32_t(3 * i + 1), uint32_t(3 * i + 2)});
  }
  VisibilityBsp big(soup);
  CHECK(big.cut_count() > 30);
  ordered = true;
  for (Vec3 eye : {Vec3(0, 0, 6), Vec3(-5, 1, 2), Vec3(2, -6, -1)}) ordered = ordered && order_is_back_to_front(big, eye, rng);
  CHECK(ordered);
  // The pieces cover each triangle exactly, and the cut keeps the orientation of every piece.
  std::vector<double> covered(soup.triangles.size(), 0);
  bool oriented = true;
  const Mesh& pieces = big.mesh();
  for (size_t t = 0; t < pieces.triangles.size(); ++t) {
    uint32_t s = big.source()[t];
    covered[s] += area(pieces, t);
    const auto& st = soup.triangles[s];
    Vec3 n0 = normalize(cross(soup.positions[st[1]] - soup.positions[st[0]], soup.positions[st[2]] - soup.positions[st[0]]));
    oriented = oriented && dot(n0, pieces.normals[pieces.triangles[t][0]]) > 1 - 1e-9;
  }
  double worst = 0;
  for (size_t s = 0; s < soup.triangles.size(); ++s) worst = std::max(worst, std::fabs(covered[s] - area(soup, s)) / area(soup, s));
  CHECK(worst < 1e-9);
  CHECK(oriented);

  // A vertex within eps of a plane counts as on it, and a triangle that only touches the plane of
  // another is not cut.
  Mesh touch;
  touch.positions = {{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}, {0, 0, 1e-12}, {1, 0, 1}, {0, 1, 1}};
  touch.triangles = {{0, 1, 2}, {3, 4, 5}};
  CHECK(VisibilityBsp(touch, 1e-9).cut_count() == 0);
}

static void tiled_arrays() {
  // FCG figure 12.41, a 4 x 3 array in 2 x 2 tiles with padding at the top.
  TiledIndex2D t(4, 3, 2);
  const size_t expected[3][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}, {8, 9, 12, 13}};
  bool figure = true;
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 4; ++x) figure = figure && t(x, y) == expected[y][x];
  CHECK(figure && t.size() == 16);
  // Any size, one index per element and all of them inside the padded array.
  TiledIndex2D u(15, 7, 4);
  std::set<size_t> seen;
  for (int y = 0; y < 7; ++y)
    for (int x = 0; x < 15; ++x) seen.insert(u(x, y));
  CHECK(seen.size() == 105 && *seen.rbegin() < u.size() && u.size() == 16 * 8);

  // The example of FCG 12.5.2, 40 x 20 x 19 in 2 x 2 x 2 macrobricks of 5 x 5 x 5 bricks, padded to
  // 40 x 20 x 20. The full expression of the book, with (x mod n) n^2 in the term of x.
  const int nx = 40, ny = 20, nz = 19, n = 5, mm = 2;
  TiledIndex3D v(nx, ny, nz, n, mm);
  CHECK(v.size() == 40 * 20 * 20);
  const size_t Ny = 20, Nz = 20, n3 = 125, m3 = 8;
  std::vector<char> used(v.size(), 0);
  bool formula = true, unique = true;
  for (size_t x = 0; x < size_t(nx); ++x)
    for (size_t y = 0; y < size_t(ny); ++y)
      for (size_t z = 0; z < size_t(nz); ++z) {
        size_t i = ((x / n) / mm) * n3 * m3 * ((Nz / n) / mm) * ((Ny / n) / mm) + ((y / n) / mm) * n3 * m3 * ((Nz / n) / mm) +
                   ((z / n) / mm) * n3 * m3 + ((x / n) % mm) * n3 * mm * mm + ((y / n) % mm) * n3 * mm +
                   ((z / n) % mm) * n3 + (x % n) * n * n + (y % n) * n + z % n;
        size_t got = v(int(x), int(y), int(z));
        formula = formula && got == i;
        unique = unique && got < v.size() && !used[got];
        if (got < v.size()) used[got] = 1;
      }
  CHECK(formula && unique);
  // The first brick fills the first n^3 places.
  size_t top = 0;
  for (int x = 0; x < n; ++x)
    for (int y = 0; y < n; ++y)
      for (int z = 0; z < n; ++z) top = std::max(top, v(x, y, z));
  CHECK(top == 124);
}

int main() {
  grid_and_kdtree();
  visibility_bsp();
  tiled_arrays();
  return check::summary("spatial");
}

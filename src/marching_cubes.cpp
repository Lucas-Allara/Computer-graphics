#include "cg/marching_cubes.h"

#include <unordered_map>

namespace cg {

#include "marching_cubes_tables.inc"

const int kCubeCorners[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
const int kCubeEdges[12][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}, {4, 5}, {5, 6},
                               {7, 6}, {4, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

int cube_case(const double v[8], double level) {
  int c = 0;
  for (int i = 0; i < 8; ++i)
    if (v[i] < level) c |= 1 << i;
  return c;
}

const int* case_triangles(int c) { return kTriTable[c]; }

Vec3 interpolate_edge(Vec3 p0, Vec3 p1, double v0, double v1, double level) {
  double t = (level - v0) / (v1 - v0);
  return p0 + (p1 - p0) * t;
}

MarchingCubesResult marching_cubes(const Grid& g, double level, bool inside_below) {
  MarchingCubesResult r;
  Mesh& m = r.mesh;
  // Key of a crossing, the grid vertex where its edge starts and the axis of the edge, or the grid
  // vertex itself (axis 3) when the crossing falls exactly on it.
  std::unordered_map<uint64_t, uint32_t> ids;
  auto crossing = [&](int i, int j, int k, int e) {
    const int* a = kCubeCorners[kCubeEdges[e][0]];
    const int* b = kCubeCorners[kCubeEdges[e][1]];
    int ai = i + a[0], aj = j + a[1], ak = k + a[2];
    int bi = i + b[0], bj = j + b[1], bk = k + b[2];
    double va = g.value(ai, aj, ak), vb = g.value(bi, bj, bk);
    double t = (level - va) / (vb - va);
    uint64_t key;
    if (t <= 0)
      key = uint64_t(g.index(ai, aj, ak)) * 4 + 3;
    else if (t >= 1)
      key = uint64_t(g.index(bi, bj, bk)) * 4 + 3;
    else
      key = uint64_t(g.index(ai, aj, ak)) * 4 + (b[0] != a[0] ? 0 : b[1] != a[1] ? 1 : 2);
    auto [it, added] = ids.insert({key, uint32_t(m.positions.size())});
    if (added) m.positions.push_back(interpolate_edge(g.point(ai, aj, ak), g.point(bi, bj, bk), va, vb, level));
    return it->second;
  };
  for (int k = 0; k < g.n; ++k)
    for (int j = 0; j < g.n; ++j)
      for (int i = 0; i < g.n; ++i) {
        double v[8];
        for (int c = 0; c < 8; ++c)
          v[c] = g.value(i + kCubeCorners[c][0], j + kCubeCorners[c][1], k + kCubeCorners[c][2]);
        int c = cube_case(v, level);
        if (c == 0 || c == 255) continue;
        ++r.active_cells;
        const int* tri = case_triangles(c);
        for (int t = 0; tri[t] >= 0; t += 3) {
          uint32_t a = crossing(i, j, k, tri[t]), b = crossing(i, j, k, tri[t + 1]), d = crossing(i, j, k, tri[t + 2]);
          if (a == b || b == d || a == d) continue;
          // The table orients the triangles towards the lower values of the field.
          if (inside_below)
            m.triangles.push_back({a, d, b});
          else
            m.triangles.push_back({a, b, d});
        }
      }
  compute_vertex_normals(m);
  return r;
}

}  // namespace cg

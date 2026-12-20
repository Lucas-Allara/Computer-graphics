// Implicit and parametric surfaces, marching cubes and subdivision.
#include "cg/halfedge.h"
#include "cg/implicit.h"
#include "cg/marching_cubes.h"
#include "cg/surfaces.h"
#include "check.h"

using namespace cg;

// Signed volume of a closed triangle mesh, positive when its faces point outwards.
static double signed_volume(const Mesh& m) {
  double v = 0;
  for (const auto& t : m.triangles) v += dot(m.positions[t[0]], cross(m.positions[t[1]], m.positions[t[2]])) / 6;
  return v;
}

static void sdf_primitives() {
  CHECK_NEAR(sd_sphere({3, 0, 0}, 1), 2, 1e-15);
  CHECK_NEAR(sd_box({2, 0, 0}, {1, 1, 1}), 1, 1e-15);
  CHECK_NEAR(sd_box({2, 2, 1}, {1, 1, 1}), std::sqrt(2.0), 1e-15);
  CHECK_NEAR(sd_box({0.5, 0, 0}, {1, 1, 1}), -0.5, 1e-15);
  CHECK_NEAR(sd_torus({2, 0, 0}, 2, 0.5), -0.5, 1e-15);
  CHECK_NEAR(sd_torus({0, 0, 0}, 2, 0.5), 1.5, 1e-15);
  CHECK_NEAR(sd_cylinder({0, 3, 0}, 1, 1), 2, 1e-15);
  CHECK_NEAR(sd_capsule({0, 2, 0}, {-1, 0, 0}, {1, 0, 0}, 0.5), 1.5, 1e-15);
  // Blending never goes above the hard union, and the R-function tends to it as alpha -> 1.
  for (double a : {-1.0, -0.2, 0.0, 0.4, 1.3})
    for (double b : {-0.7, 0.1, 0.5}) {
      CHECK(smooth_union(a, b, 0.5) <= std::min(a, b) + 1e-15);
      CHECK_NEAR(rfunction_union(a, b, 1 - 1e-12), std::min(a, b), 1e-5);
      CHECK_NEAR(rfunction_intersection(a, b, 1 - 1e-12), std::max(a, b), 1e-5);
    }
  CHECK_NEAR(smooth_union(0.0, 3.0, 0.5), 0.0, 0);  // far apart there is no blending
  // Kernels are 1 at the center and vanish at the radius (Blinn's falls to 1 %).
  for (Kernel k : {Kernel::Metaball, Kernel::SoftObject, Kernel::Wyvill}) {
    CHECK_NEAR(kernel(k, 0, 2), 1, 1e-15);
    CHECK_NEAR(kernel(k, 2, 2), 0, 1e-15);
    CHECK(kernel(k, 0.5, 2) > kernel(k, 1.5, 2));
  }
  CHECK_NEAR(kernel(Kernel::Blinn, 2, 2), 0.01, 1e-15);
  // The CSG tree evaluates like the expression it encodes.
  auto tree = csg(CsgNode::Op::Subtraction, csg_leaf([](Vec3 p) { return sd_box(p, Vec3(1.0)); }),
                  csg_leaf([](Vec3 p) { return sd_sphere(p, 1.2); }));
  Vec3 q(0.9, 0.95, 0.1);
  CHECK_NEAR(tree->eval(q), op_subtraction(sd_box(q, Vec3(1.0)), sd_sphere(q, 1.2)), 0);
  // The gradient of a distance has unit length.
  Field f = [](Vec3 p) { return sd_sphere(p - Vec3(0.2, 0, 0), 1); };
  CHECK_NEAR(length(gradient(f, {1, 2, 3})), 1, 1e-6);
}

static void tables() {
  for (int c = 0; c < 256; ++c) {
    const int* t = case_triangles(c);
    int len = 0;
    while (len < 16 && t[len] >= 0) ++len;
    CHECK(len % 3 == 0);
    // Every edge used by a triangle has its two corners on different sides of the level.
    bool ok = true;
    for (int i = 0; i < len; ++i) {
      int a = kCubeEdges[t[i]][0], b = kCubeEdges[t[i]][1];
      ok &= bool(c & (1 << a)) != bool(c & (1 << b));
    }
    CHECK(ok);
  }
  double v[8] = {0, 1, 1, 1, 1, 1, 1, 1};
  CHECK(cube_case(v, 0.5) == 1);
  // The level 1 between values 0 and 4 lies a quarter of the way.
  CHECK_CLOSE(interpolate_edge({0, 0, 0}, {4, 8, 12}, 0, 4, 1), Vec3(1, 2, 3), 1e-15);
  CHECK_CLOSE(interpolate_edge({4, 8, 12}, {0, 0, 0}, 4, 0, 1), Vec3(1, 2, 3), 1e-15);
  CHECK_CLOSE(interpolate_edge({4, 8, 12}, {0, 0, 0}, 4, 0, 3), Vec3(3, 6, 9), 1e-15);
}

static void marching() {
  // Sphere as an SDF, inside below zero.
  Field sphere = [](Vec3 p) { return sd_sphere(p, 0.8); };
  Grid g = sample_grid(sphere, Vec3(-1), Vec3(1), 32);
  MarchingCubesResult r = marching_cubes(g, 0, true);
  TopologyReport t = analyze(HalfedgeMesh::build(to_poly(r.mesh)));
  CHECK(t.closed && t.euler == 2 && t.non_manifold_vertices == 0);
  double worst = 0;
  for (Vec3 p : r.mesh.positions) worst = std::max(worst, std::fabs(length(p) - 0.8));
  CHECK(worst < 2.0 / 32 * 0.1);
  double vol = signed_volume(r.mesh), exact = 4.0 / 3 * kPi * 0.8 * 0.8 * 0.8;
  CHECK(vol > 0);
  CHECK_NEAR(vol / exact, 1, 0.01);
  CHECK(r.active_cells > 0);
  // Metaballs, inside above the level, also come out facing outwards.
  std::vector<Blob> blobs = {{{-0.4, 0, 0}, 1.0}, {{0.4, 0, 0}, 1.0}};
  Grid gb = sample_grid([&](Vec3 p) { return blob_field(p, blobs, Kernel::Wyvill); }, Vec3(-1.5), Vec3(1.5), 40);
  MarchingCubesResult rb = marching_cubes(gb, 0.3, false);
  CHECK(signed_volume(rb.mesh) > 0);
  CHECK(analyze(HalfedgeMesh::build(to_poly(rb.mesh))).genus == 0);
  // A torus has genus one.
  Grid gt = sample_grid([](Vec3 p) { return sd_torus(p, 0.6, 0.25); }, Vec3(-1), Vec3(1), 40);
  CHECK(analyze(HalfedgeMesh::build(to_poly(marching_cubes(gt, 0, true).mesh))).genus == 1);
  // A linear field is reproduced exactly. The plane z = 0.3 through a 4 x 4 x 4 grid crosses 16
  // cells, two triangles each, with 25 shared vertices.
  Grid gp = sample_grid([](Vec3 p) { return p.z - 0.3; }, Vec3(-1), Vec3(1), 4);
  MarchingCubesResult rp = marching_cubes(gp, 0, true);
  CHECK(rp.mesh.triangles.size() == 32 && rp.mesh.positions.size() == 25 && rp.active_cells == 16);
  for (Vec3 p : rp.mesh.positions) CHECK_NEAR(p.z, 0.3, 1e-15);
  // The level exactly at grid vertices gives neither duplicated vertices nor collapsed triangles.
  Grid ge = sample_grid([](Vec3 p) { return p.z; }, Vec3(-1), Vec3(1), 4);
  MarchingCubesResult re = marching_cubes(ge, 0, true);
  CHECK(re.mesh.positions.size() == 25);
  bool degenerate = false;
  for (const auto& tri : re.mesh.triangles)
    degenerate |= length(cross(re.mesh.positions[tri[1]] - re.mesh.positions[tri[0]],
                               re.mesh.positions[tri[2]] - re.mesh.positions[tri[0]])) < 1e-12;
  CHECK(!degenerate);
  // Constant fields and levels out of range give an empty mesh.
  Grid gc = sample_grid([](Vec3) { return 0.35; }, Vec3(-1), Vec3(1), 4);
  CHECK(marching_cubes(gc, 0.35, true).mesh.triangles.empty());
}

static void parametric() {
  // Bilinear patch, a Bezier patch of degree 1 x 1.
  ControlNet bil = {{{0, 0, 0}, {1, 0, 1}}, {{0, 1, 2}, {1, 1, -1}}};
  Vec3 p = bezier_patch(bil, 0.25, 0.75);
  Vec3 expected = lerp(lerp(bil[0][0], bil[0][1], 0.25), lerp(bil[1][0], bil[1][1], 0.25), 0.75);
  CHECK_CLOSE(p, expected, 1e-15);
  ControlNet net(4, std::vector<Vec3>(4));
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) net[i][j] = Vec3(j, i, std::sin(i + 2.0 * j));
  CHECK_CLOSE(bezier_patch(net, 0, 0), net[0][0], 1e-15);
  CHECK_CLOSE(bezier_patch(net, 1, 1), net[3][3], 1e-15);
  // NURBS torus, every point at distance r from the core circle.
  NurbsSurface torus = nurbs_torus(1.0, 0.35);
  double worst = 0;
  for (int i = 0; i <= 40; ++i)
    for (int j = 0; j <= 40; ++j) {
      Vec3 q = torus.eval(i / 40.0, j / 40.0);
      double ring = std::sqrt(q.x * q.x + q.z * q.z) - 1.0;
      worst = std::max(worst, std::fabs(std::sqrt(ring * ring + q.y * q.y) - 0.35));
    }
  CHECK(worst < 1e-12);
  Mesh m = tessellate([](double u, double v) { return Vec3(u, v, u * v); }, 8, 5);
  CHECK(m.positions.size() == 9 * 6 && m.triangles.size() == 80);
  CHECK(m.normals[0].z > 0);
}

static void subdivision() {
  PolyMesh cube;
  for (int i = 0; i < 8; ++i) cube.positions.push_back({double(i & 1) * 2 - 1, double((i >> 1) & 1) * 2 - 1, double((i >> 2) & 1) * 2 - 1});
  cube.faces = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
  PolyMesh s1 = catmull_clark(cube);
  TopologyReport t = analyze(HalfedgeMesh::build(s1));
  CHECK(t.vertices == 26 && t.edges == 48 && t.faces == 24 && t.closed && t.euler == 2);
  for (const auto& f : s1.faces) CHECK(f.size() == 4);
  // Original corners move to (Q + 2R + (n - 3) P) / n = 5/9 of the way for a cube, by symmetry.
  CHECK_CLOSE(s1.positions[7], Vec3(5.0 / 9), 1e-14);
  PolyMesh s3 = catmull_clark(catmull_clark(s1));
  CHECK(s3.faces.size() == 24 * 16);
  double rmin = 1e9, rmax = 0;
  for (Vec3 p : s3.positions) rmin = std::min(rmin, length(p)), rmax = std::max(rmax, length(p));
  CHECK(rmax < std::sqrt(3.0) && rmin > 0.5);
  // On an open grid the boundary is kept and the mesh stays open with one boundary loop.
  PolyMesh plane = weld(make_plane(1, 3));
  TopologyReport tp = analyze(HalfedgeMesh::build(catmull_clark(plane)));
  CHECK(!tp.closed && tp.boundary_loops == 1);
}

int main() {
  sdf_primitives();
  tables();
  marching();
  parametric();
  subdivision();
  return check::summary("surfaces");
}

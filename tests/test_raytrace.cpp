// Ray generation, intersections, the BVH and the Whitted tracer.
#include <algorithm>

#include "cg/pathtrace.h"
#include "cg/raytrace.h"
#include "cg/scenes.h"
#include "cg/transform.h"
#include "check.h"

using namespace cg;

static void intersections() {
  double t, beta, gamma;
  Ray r{{0, 0, -5}, {0, 0, 1}};
  CHECK(intersect_sphere(r, {0, 0, 0}, 1, 0, kInfinity, t) && std::fabs(t - 4) < 1e-15);
  CHECK(intersect_sphere(r, {0, 0, 0}, 1, 4.5, kInfinity, t) && std::fabs(t - 6) < 1e-15);  // far root
  CHECK(!intersect_sphere(r, {0, 0, 0}, 1, 0, 3.9, t));
  CHECK(!intersect_sphere(r, {0, 1.01, 0}, 1, 0, kInfinity, t));
  CHECK(!intersect_sphere({{0, 0, 5}, {0, 0, 1}}, {0, 0, 0}, 1, 0, kInfinity, t));  // behind
  CHECK(intersect_plane(r, {0, 0, 2}, {0, 0, -1}, 0, kInfinity, t) && std::fabs(t - 7) < 1e-15);
  CHECK(!intersect_plane(r, {1, 0, 0}, {1, 0, 0}, 0, kInfinity, t));  // parallel
  Vec3 a(-1, -1, 0), b(2, -1, 0), c(-1, 3, 0);
  Rng rng(7);
  bool ok = true;
  for (int i = 0; i < 1000; ++i) {
    Vec3 target(rng.uniform() * 4 - 1.5, rng.uniform() * 5 - 1.5, 0);
    Ray q{{0.3, 0.2, 4}, normalize(target - Vec3(0.3, 0.2, 4))};
    double ex = 0, ey = 0;
    // Expected barycentrics of the target, from the 2D edge functions.
    double area = (b - a).x * (c - a).y - (b - a).y * (c - a).x;
    ex = ((target - a).x * (c - a).y - (target - a).y * (c - a).x) / area;
    ey = ((b - a).x * (target - a).y - (b - a).y * (target - a).x) / area;
    bool inside = ex >= 0 && ey >= 0 && ex + ey <= 1;
    bool hit = intersect_triangle(q, a, b, c, 0, kInfinity, t, beta, gamma);
    ok &= hit == inside;
    if (hit) ok &= std::fabs(beta - ex) < 1e-12 && std::fabs(gamma - ey) < 1e-12 && check::dist(q.at(t), target) < 1e-12;
  }
  CHECK(ok);
  // FCG 4, exercises 1 and 2, the debugging cases of the book. The ray (1, 1, 1) + t (-1, -1, -1)
  // meets the unit sphere at t = 1 -+ 1 / sqrt(3), and the triangle (1, 0, 0), (0, 1, 0), (0, 0, 1)
  // at t = 2 / 3 with barycentric coordinates 1 / 3.
  Ray book{{1, 1, 1}, {-1, -1, -1}};
  CHECK(intersect_sphere(book, {0, 0, 0}, 1, 0, kInfinity, t));
  CHECK_NEAR(t, 1 - 1 / std::sqrt(3.0), 1e-15);
  CHECK(intersect_sphere(book, {0, 0, 0}, 1, 0.5, kInfinity, t));
  CHECK_NEAR(t, 1 + 1 / std::sqrt(3.0), 1e-15);
  CHECK(intersect_triangle(book, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0, kInfinity, t, beta, gamma));
  CHECK_NEAR(t, 2.0 / 3, 1e-15);
  CHECK_NEAR(beta, 1.0 / 3, 1e-15);
  CHECK_NEAR(gamma, 1.0 / 3, 1e-15);
}

static void sphere_tracing() {
  Field sdf = [](Vec3 p) { return sd_sphere(p, 1); };
  Rng rng(3);
  double worst = 0;
  bool all_hit = true;
  for (int i = 0; i < 500; ++i) {
    Vec3 target(rng.uniform() * 1.6 - 0.8, rng.uniform() * 1.6 - 0.8, 0);
    Ray r{{0, 0, -5}, normalize(target - Vec3(0, 0, -5))};
    double t_exact, t;
    if (!intersect_sphere(r, {0, 0, 0}, 1, 0, kInfinity, t_exact)) continue;
    all_hit &= sphere_trace(sdf, r, 0, 100, 512, 1e-7, t);
    worst = std::max(worst, std::fabs(t - t_exact));
  }
  CHECK(all_hit && worst < 1e-5);
  double t;
  int steps;
  // A ray that misses leaves [0, 100] after a few steps, each about twice as long as the last.
  CHECK(!sphere_trace(sdf, {{0, 0, -5}, {0, 1, 0}}, 0, 100, 512, 1e-7, t, &steps) && steps < 20);
  // Along the axis the first step already lands on the surface.
  CHECK(sphere_trace(sdf, {{0, 0, -5}, {0, 0, 1}}, 0, 100, 512, 1e-7, t, &steps) && steps <= 2);
}

static void cameras() {
  RayCamera cam = RayCamera::look_at({1, 2, 5}, {1, 2, 0}, {0, 1, 0}, radians(60), 2.0);
  int w = 200, h = 100;
  CHECK_CLOSE(cam.generate(w / 2.0, h / 2.0, w, h).direction, Vec3(0, 0, -1), 1e-15);
  Vec3 top = cam.generate(w / 2.0, 0, w, h).direction, right = cam.generate(w, h / 2.0, w, h).direction;
  CHECK_NEAR(degrees(std::acos(-top.z)), 30, 1e-12);
  CHECK(top.y > 0 && right.x > 0);  // y grows downwards in the image
  CHECK_NEAR(right.x / -right.z, 2 * std::tan(radians(30)), 1e-12);
  cam.orthographic = true;
  Ray o1 = cam.generate(0.5, 0.5, w, h), o2 = cam.generate(w - 0.5, h - 0.5, w, h);
  CHECK_CLOSE(o1.direction, o2.direction, 0);
  CHECK_NEAR(dot(o1.origin - cam.eye, cam.w), 0, 1e-15);
}

static void bvh() {
  Mesh m = make_torus(1, 0.3, 96, 48);
  for (Vec3& p : m.positions) p = transform_point(rotate_x(0.4), p);
  Bvh tree(m);
  CHECK(tree.node_count() > 1);
  Rng rng(11);
  Bvh::Stats s_bvh, s_brute;
  int hits = 0;
  bool same = true;
  for (int i = 0; i < 5000; ++i) {
    Vec3 o(rng.uniform() * 4 - 2, rng.uniform() * 4 - 2, rng.uniform() * 4 - 2);
    Vec3 d = normalize(Vec3(rng.uniform() - 0.5, rng.uniform() - 0.5, rng.uniform() - 0.5));
    Bvh::Hit h1, h2;
    bool a = tree.intersect({o, d}, 1e-9, kInfinity, h1, &s_bvh);
    bool b = tree.intersect_brute_force({o, d}, 1e-9, kInfinity, h2, &s_brute);
    same &= a == b;
    if (a && b) same &= std::fabs(h1.t - h2.t) < 1e-12, ++hits;
  }
  CHECK(same && hits > 500);
  CHECK(s_brute.triangle_tests == 5000L * long(m.triangles.size()));
  CHECK(s_bvh.triangle_tests * 50 < s_brute.triangle_tests);
  CHECK_CLOSE(tree.bounds().center(), Vec3(0.0), 1e-9);
  // The stored tree, as the engine copies it to the GPU: every triangle in exactly one leaf, inside
  // the box of that leaf, and every inner node with two children.
  std::vector<int> seen(m.triangles.size(), 0);
  bool inside = true, inner = true;
  for (const Bvh::Node& n : tree.nodes()) {
    if (n.left >= 0) {
      inner &= n.right > 0 && size_t(n.left) < tree.node_count() && size_t(n.right) < tree.node_count();
      continue;
    }
    for (int k = n.first; k < n.first + n.count; ++k) {
      const uint32_t t = tree.order()[size_t(k)];
      ++seen[t];
      for (uint32_t v : m.triangles[t]) {
        const Vec3 p = m.positions[v];
        inside &= p.x >= n.box.lo.x - 1e-12 && p.y >= n.box.lo.y - 1e-12 && p.z >= n.box.lo.z - 1e-12 &&
                  p.x <= n.box.hi.x + 1e-12 && p.y <= n.box.hi.y + 1e-12 && p.z <= n.box.hi.z + 1e-12;
      }
    }
  }
  CHECK(inner && inside);
  CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
}

static void whitted() {
  Scene scene;
  RtMaterial floor_mat;
  floor_mat.color = Vec3(0.5);
  int floor_id = scene.add_material(floor_mat);
  RtMaterial ball_mat;
  ball_mat.color = Vec3(0.9, 0.2, 0.2);
  int ball_id = scene.add_material(ball_mat);
  scene.planes.push_back({{0, 0, 0}, {0, 1, 0}, floor_id});
  scene.spheres.push_back({{0, 2, 0}, 0.5, ball_id});
  scene.ambient = Vec3(0.1);
  Light sun;
  sun.direction = Vec3(0, 1, 0);
  scene.lights = {sun};
  WhittedOptions o;
  Ray down_shadow{{0, 1, 0}, {0, -1, 0}}, down_lit{{3, 1, 0}, {0, -1, 0}};
  CHECK_CLOSE(trace_whitted(scene, down_lit, 0, o), Vec3(0.05 + 0.5), 1e-12);
  CHECK_CLOSE(trace_whitted(scene, down_shadow, 0, o), Vec3(0.05), 1e-12);
  o.shadows = false;
  CHECK_CLOSE(trace_whitted(scene, down_shadow, 0, o), Vec3(0.55), 1e-12);
  // Lambert's cosine, light at 60 degrees from the normal gives half.
  scene.lights[0].direction = normalize(Vec3(std::sqrt(3.0), 1, 0));
  CHECK_CLOSE(trace_whitted(scene, down_lit, 0, o), Vec3(0.05 + 0.25), 1e-12);

  // A perfect mirror floor shows an emissive sphere where the reflected ray goes.
  Scene mirror;
  RtMaterial mm;
  mm.color = Vec3(0.0);
  mm.mirror = 1;
  RtMaterial lamp;
  lamp.color = Vec3(0.0);
  lamp.emission = Vec3(1, 0, 0);
  mirror.planes.push_back({{0, 0, 0}, {0, 1, 0}, mirror.add_material(mm)});
  mirror.spheres.push_back({{0, 1, 1}, 0.2, mirror.add_material(lamp)});
  mirror.background = Vec3(0, 0, 1);
  Ray towards_floor{{0, 1, -1}, normalize(Vec3(0, -1, 1))};
  CHECK_CLOSE(trace_whitted(mirror, towards_floor, 0, WhittedOptions{}), Vec3(1, 0, 0), 1e-12);
  CHECK_CLOSE(trace_whitted(mirror, {{0, 1, -1}, normalize(Vec3(0, -1, 3))}, 0, WhittedOptions{}), Vec3(0, 0, 1), 1e-12);

  // A clear glass ball neither absorbs nor emits, so with Schlick's weights summing to one it
  // shows the background unchanged, up to what is lost at the maximum depth.
  Scene glass;
  RtMaterial gm;
  gm.color = Vec3(0.0);
  gm.transparency = 1;
  glass.spheres.push_back({{0, 0, 0}, 1, glass.add_material(gm)});
  glass.background = Vec3(0.3, 0.6, 0.9);
  WhittedOptions deep;
  deep.max_depth = 20;
  Rng rng(5);
  double worst = 0;
  for (int i = 0; i < 50; ++i) {
    Vec3 target(rng.uniform() * 1.4 - 0.7, rng.uniform() * 1.4 - 0.7, 0);
    Ray r{{0, 0, -4}, normalize(target - Vec3(0, 0, -4))};
    worst = std::max(worst, check::dist(trace_whitted(glass, r, 0, deep), glass.background));
  }
  CHECK(worst < 1e-9);

  // Quads are one parallelogram, and the SDF part of a scene is found by sphere tracing.
  Scene mixed;
  int white = mixed.add_material(RtMaterial{});
  mixed.quads.push_back({{-1, -1, 2}, {2, 0, 0}, {0, 2, 0}, white});
  mixed.sdf = [](Vec3 p) { return sd_box(p - Vec3(5, 0, 0), Vec3(0.5)); };
  mixed.sdf_material = [white](Vec3) { return white; };
  SurfaceHit h;
  CHECK(mixed.intersect({{0.9, 0.9, 0}, {0, 0, 1}}, 0, kInfinity, h) && std::fabs(h.t - 2) < 1e-15);
  CHECK(!h.front_face && h.normal.z < 0);  // the quad faces +z, the ray comes from -z
  CHECK(!mixed.intersect({{1.1, 0, 0}, {0, 0, 1}}, 0, kInfinity, h));
  CHECK(mixed.intersect({{5.2, 0.1, -3}, {0, 0, 1}}, 0, kInfinity, h) && std::fabs(h.t - 2.5) < 1e-3);
  CHECK_CLOSE(h.normal, Vec3(0, 0, -1), 1e-3);
}

static void beer_and_instancing() {
  // Beer's law (FCG 13.1). With index 1 nothing bends and Schlick gives no reflection, so a ray
  // through the center of a unit ball crosses 2 - epsilon units of glass and keeps a^(2 - epsilon)
  // of the white background.
  Scene glass;
  RtMaterial tinted;
  tinted.color = Vec3(0.0);
  tinted.transparency = 1;
  tinted.ior = 1;
  tinted.attenuation = Vec3(0.5, 0.25, 1);
  glass.spheres.push_back({{0, 0, 0}, 1, glass.add_material(tinted)});
  glass.background = Vec3(1.0);
  glass.ambient = Vec3(0.0);
  WhittedOptions o;
  double s = 2 - o.epsilon;
  CHECK_CLOSE(trace_whitted(glass, {{0, 0, -5}, {0, 0, 1}}, 0, o), Vec3(std::pow(0.5, s), std::pow(0.25, s), 1), 1e-12);

  // Instancing (FCG 13.2). A unit sphere scaled by (2, 1, 1), rotated 45 degrees about z and moved
  // to (1, 0, 0) is an ellipsoid with its long axis along (1, 1, 0).
  auto ball = std::make_shared<Scene>();
  ball->spheres.push_back({{0, 0, 0}, 1, 0});
  Mat4 m = translate({1, 0, 0}) * rotate_z(radians(45)) * scale(Vec3(2, 1, 1));
  Scene world;
  world.add_material(RtMaterial{});
  world.instances.push_back(make_instance(ball, m, 0));
  Vec3 c(1, 0, 0), long_axis = normalize(Vec3(1, 1, 0)), short_axis = normalize(Vec3(-1, 1, 0));
  SurfaceHit h;
  CHECK(world.intersect({c + long_axis * 5, -long_axis}, 0, kInfinity, h));
  CHECK_NEAR(h.t, 3, 1e-12);
  CHECK_CLOSE(h.normal, long_axis, 1e-12);
  CHECK(world.intersect({c + short_axis * 5, -short_axis}, 0, kInfinity, h));
  CHECK_NEAR(h.t, 4, 1e-12);
  // At any point M q of the ellipsoid, q on the unit sphere, the normal is along M^-T q.
  Vec3 q = normalize(Vec3(0.3, 0.5, 0.8)), p = transform_point(m, q);
  Vec3 n = normalize(transpose(upper_left(inverse(m))) * q);
  CHECK(world.intersect({p + n * 2, -n}, 0, kInfinity, h));
  CHECK_CLOSE(h.point, p, 1e-12);
  CHECK_CLOSE(h.normal, n, 1e-12);

  // An instance of a mesh finds the same hits as the mesh moved to its place, with face normals.
  Mesh torus = make_torus(1, 0.35, 24, 12);
  torus.normals.clear();
  auto shared = std::make_shared<Scene>();
  shared->add_mesh(torus, 0);
  Mat4 place = translate({0.5, -0.2, 0.3}) * rotate_x(0.7) * scale(Vec3(1.5, 0.8, 1.1));
  Mesh moved = torus;
  for (Vec3& v : moved.positions) v = transform_point(place, v);
  Scene by_instance, by_copy;
  by_instance.add_material(RtMaterial{});
  by_copy.add_material(RtMaterial{});
  by_instance.instances.push_back(make_instance(shared, place, 0));
  by_copy.add_mesh(moved, 0);
  Rng rng(3);
  int hits = 0;
  bool same = true;
  for (int i = 0; i < 2000; ++i) {
    Vec3 o3(rng.uniform() * 6 - 3, rng.uniform() * 6 - 3, -6), target(rng.uniform() * 4 - 2, rng.uniform() * 4 - 2, 0);
    Ray r{o3, normalize(target - o3)};
    SurfaceHit a, b;
    bool ha = by_instance.intersect(r, 0, kInfinity, a), hb = by_copy.intersect(r, 0, kInfinity, b);
    same &= ha == hb;
    if (ha && hb) {
      ++hits;
      same &= std::fabs(a.t - b.t) < 1e-9 && check::dist(a.normal, b.normal) < 1e-9 && a.front_face == b.front_face;
    }
  }
  CHECK(same && hits > 300);
}

static void csg() {
  // FCG 13.3 with two unit spheres centered at 0 and at (1, 0, 0) and a ray along +x from x = -5,
  // which is inside the first for t in [4, 6] and inside the second for t in [5, 7].
  Ray r{{-5, 0, 0}, {1, 0, 0}};
  Vec3 left(-1, 0, 0), right(1, 0, 0);
  auto solid = [](int op) {
    Csg c;
    int a = c.sphere({0, 0, 0}, 1), b = c.sphere({1, 0, 0}, 1);
    if (op == 0) c.union_of(a, b);
    if (op == 1) c.intersection_of(a, b);
    if (op == 2) c.difference_of(a, b);
    if (op == 3) c.difference_of(b, a);
    return c;
  };
  struct Expected {
    double t0, t1;
    Vec3 n0, n1;
  };
  // In a - b the ray leaves at x = 0, where it enters b, and the outward normal there is the flipped
  // normal of b. In b - a it enters at x = 1, where it leaves a.
  Expected cases[] = {{4, 7, left, right}, {5, 6, left, right}, {4, 5, left, right}, {6, 7, left, right}};
  for (int op = 0; op < 4; ++op) {
    Csg c = solid(op);
    auto spans = c.spans(r, 2);  // the root, after the two spheres
    CHECK(spans.size() == 1);
    CHECK_NEAR(spans[0].t0, cases[op].t0, 1e-15);
    CHECK_NEAR(spans[0].t1, cases[op].t1, 1e-15);
    CHECK_CLOSE(spans[0].n0, cases[op].n0, 1e-15);
    CHECK_CLOSE(spans[0].n1, cases[op].n1, 1e-15);
    double t;
    Vec3 n;
    CHECK(c.intersect(r, 0, kInfinity, t, n) && t == cases[op].t0);
    // From inside the result the hit is the far end.
    CHECK(c.intersect(r, (cases[op].t0 + cases[op].t1) / 2, kInfinity, t, n) && t == cases[op].t1);
    CHECK(!c.intersect(r, 0, cases[op].t0, t, n));
  }
  // Two boxes that only share a face have an empty intersection, whatever the order.
  for (bool swap : {false, true}) {
    Csg c;
    int a = c.box({0, 0, 0}, {1, 1, 1}), b = c.box({1, 0, 0}, {2, 1, 1});
    swap ? c.intersection_of(b, a) : c.intersection_of(a, b);
    double t;
    Vec3 n;
    CHECK(!c.intersect({{-1, 0.5, 0.5}, {1, 0, 0}}, 0, kInfinity, t, n));
  }
  // A box with a ball taken out of a corner. A ray at the corner hits the inside of the ball.
  Csg carved;
  carved.difference_of(carved.box({-1, -1, -1}, {1, 1, 1}), carved.sphere({1, 1, 1}, 1));
  double t;
  Vec3 n;
  Vec3 o3(2, 2, 2), d = normalize(Vec3(-1, -1, -1));
  CHECK(carved.intersect({o3, d}, 0, kInfinity, t, n));
  CHECK_CLOSE(o3 + d * t, Vec3(1 - 1 / std::sqrt(3.0)), 1e-12);
  CHECK_CLOSE(n, -d, 1e-12);  // towards the center of the ball that was taken out
  CHECK(carved.intersect({{-3, 0, 0}, {1, 0, 0}}, 0, kInfinity, t, n) && t == 2);
  CHECK_CLOSE(n, Vec3(-1, 0, 0), 0);
}

static void distribution() {
  // FCG 13.4.1, one sample in each cell of the grid, and the shuffle is a permutation.
  Rng rng(11);
  const int n = 5;
  std::vector<Vec2> s = jittered(n, rng);
  bool cells = s.size() == size_t(n * n);
  for (int q = 0; q < n; ++q)
    for (int p = 0; p < n; ++p) {
      Vec2 v = s[size_t(q * n + p)];
      cells &= int(v.x * n) == p && int(v.y * n) == q;
    }
  CHECK(cells);
  std::vector<int> order(100);
  for (int i = 0; i < 100; ++i) order[size_t(i)] = i;
  std::vector<int> mixed = order;
  shuffle(mixed, rng);
  CHECK(mixed != order);
  std::sort(mixed.begin(), mixed.end());
  CHECK(mixed == order);

  // Depth of field (FCG 13.4.3). Every point of the lens sends the ray of a pixel through the same
  // point of the focus plane, and the center of the lens gives the ray of the pinhole camera.
  RayCamera cam = RayCamera::look_at({0, 1, 5}, {0, 0, 0}, {0, 1, 0}, radians(50), 1.5);
  Ray pin = cam.generate(37.5, 20.5, 120, 80);
  cam.aperture = 0.4;
  cam.focus_distance = 3;
  auto on_focus_plane = [&](const Ray& r) {
    double t = (cam.focus_distance - dot(r.origin - cam.eye, -cam.w)) / dot(r.direction, -cam.w);
    return r.at(t);
  };
  Ray center = cam.generate(37.5, 20.5, 120, 80, {0.5, 0.5});
  CHECK_CLOSE(center.origin, pin.origin, 1e-15);
  CHECK_CLOSE(center.direction, pin.direction, 1e-15);
  for (Vec2 lens : {Vec2(0.1, 0.2), Vec2(0.9, 0.7), Vec2(0.3, 0.95)}) {
    Ray r = cam.generate(37.5, 20.5, 120, 80, lens);
    CHECK(check::dist(r.origin, cam.eye) > 0.05);
    CHECK_CLOSE(on_focus_plane(r), on_focus_plane(pin), 1e-12);
  }

  // Soft shadows (FCG 13.4.2). A ball of radius 0.5 at height 1 under a 2 x 2 light at height 3.
  // The floor below the ball sees no point of the light, a point far away sees all of them and
  // one at x = 0.8 sees some.
  Scene scene;
  RtMaterial white;
  white.color = Vec3(1.0);
  scene.planes.push_back({{0, 0, 0}, {0, 1, 0}, scene.add_material(white)});
  scene.spheres.push_back({{0, 1, 0}, 0.5, scene.add_material(white)});
  scene.ambient = Vec3(0.0);
  scene.area_lights.push_back({{-1, 3, -1}, {2, 0, 0}, {0, 0, 2}});
  WhittedOptions o;
  auto lit_samples = [&](double x) {
    int lit = 0;
    for (Vec2 l : jittered(6, rng)) {
      Ray r{{x, 1, 3}, normalize(Vec3(0, -1, -3))};
      lit += trace_whitted(scene, r, 0, o, {l, {0.5, 0.5}}).x > 0;
    }
    return lit;
  };
  CHECK(lit_samples(0) == 0);
  CHECK(lit_samples(5) == 36);
  int some = lit_samples(0.8);
  CHECK(some > 0 && some < 36);

  // Glossy reflection (FCG 13.4.4). The center of the square is the mirror direction, and a ray
  // that the square pushes below the surface returns black.
  Scene metal;
  RtMaterial mm;
  mm.color = Vec3(0.0);
  mm.mirror = 1;
  int sharp = metal.add_material(mm);
  mm.gloss = 1;
  int brushed = metal.add_material(mm);
  metal.planes.push_back({{0, 0, 0}, {0, 1, 0}, brushed});
  metal.background = Vec3(1.0);
  metal.ambient = Vec3(0.0);
  Ray grazing{{-10, 0.5, 0}, normalize(Vec3(1, -0.05, 0))};
  CHECK_CLOSE(trace_whitted(metal, grazing, 0, o, {{0.5, 0.5}, {0.5, 0.5}}), Vec3(1.0), 0);
  int black = 0;
  for (Vec2 g : {Vec2(0, 0), Vec2(0, 1), Vec2(1, 0), Vec2(1, 1)})
    black += trace_whitted(metal, grazing, 0, o, {{0.5, 0.5}, g}).x == 0;
  CHECK(black > 0);
  metal.planes[0].material = sharp;
  CHECK_CLOSE(trace_whitted(metal, grazing, 0, o, {{0.5, 0.5}, {0, 0}}), Vec3(1.0), 0);

  // Motion blur (FCG 13.4.5). A ray at time T sees the ball at center + T motion.
  Scene moving;
  moving.spheres.push_back({{0, 0, 0}, 0.5, moving.add_material(white), {2, 0, 0}});
  SurfaceHit h;
  CHECK(!moving.intersect({{1, 0, -5}, {0, 0, 1}, 0.0}, 0, kInfinity, h));
  CHECK(moving.intersect({{1, 0, -5}, {0, 0, 1}, 0.5}, 0, kInfinity, h) && std::fabs(h.t - 4.5) < 1e-15);
}

static void sdf_and_analytic() {
  // The scene of spheres and cubes as one distance field and as analytic objects and meshes. Both give the same
  // color except on silhouettes and on the edges of the checker, where a pixel without
  // antialiasing can fall on either side.
  const int w = 96, h = 72;
  SceneSetup a = spheres_and_cubes(double(w) / h, true), b = spheres_and_cubes(double(w) / h, false);
  WhittedOptions o;
  Image ia = render_whitted(a.scene, a.camera, w, h, o), ib = render_whitted(b.scene, b.camera, w, h, o);
  int close = 0;
  for (size_t i = 0; i < ia.pixels.size(); ++i) close += check::dist(ia.pixels[i], ib.pixels[i]) < 1e-2;
  CHECK(close > 0.97 * ia.pixels.size());
}

int main() {
  intersections();
  sphere_tracing();
  cameras();
  bvh();
  whitted();
  beer_and_instancing();
  csg();
  distribution();
  sdf_and_analytic();
  return check::summary("raytrace");
}

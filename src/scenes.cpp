#include "cg/scenes.h"

#include "cg/transform.h"

namespace cg {

namespace {

Mesh transformed(Mesh m, const Mat4& model) {
  for (Vec3& p : m.positions) p = transform_point(model, p);
  Mat3 nm = normal_matrix(model);
  for (Vec3& n : m.normals) n = normalize(nm * n);
  return m;
}

}  // namespace

SceneSetup spheres_and_cubes(double aspect, bool as_sdf) {
  SceneSetup s;
  Scene& sc = s.scene;
  auto material = [&](Vec3 color) {
    RtMaterial m;
    m.color = color * 0.72;
    m.ks = Vec3(0.3);
    m.shininess = 48;
    m.mirror = 0.35;
    return sc.add_material(m);
  };
  int floor_id = material({0.78, 0.78, 0.73});
  sc.materials[floor_id].checker = 1;
  sc.materials[floor_id].checker_color = Vec3(0.18, 0.23, 0.28) * 0.72;
  int ids[4] = {material({0.85, 0.24, 0.15}), material({0.17, 0.46, 0.72}), material({0.88, 0.62, 0.19}),
                material({0.25, 0.57, 0.39})};
  // An ambient Ka = 0.28 color under Ia = 0.8, written as this ambient times Kd = 0.72 color.
  sc.ambient = Vec3(0.28 * 0.8 / 0.72);
  sc.background = Vec3(0.68, 0.77, 0.84);
  Light light;
  light.type = LightType::Point;
  light.position = Vec3(-3, 5, 4);
  sc.lights = {light};

  const Vec3 sphere_center[2] = {{-1.25, 0.8, 0.35}, {0.65, 0.62, 1.05}};
  const double sphere_radius[2] = {0.8, 0.62};
  const Vec3 cube_center[2] = {{1.35, 0.6, -0.85}, {-0.4, 0.38, -1.5}};
  const double cube_half[2] = {0.6, 0.38};
  if (as_sdf) {
    auto object = [=](Vec3 p, int i) {
      if (i == 0) return p.y;
      if (i <= 2) return sd_sphere(p - sphere_center[i - 1], sphere_radius[i - 1]);
      return sd_box(p - cube_center[i - 3], Vec3(cube_half[i - 3]));
    };
    sc.sdf = [=](Vec3 p) {
      double d = object(p, 0);
      for (int i = 1; i < 5; ++i) d = std::min(d, object(p, i));
      return d;
    };
    sc.sdf_material = [=](Vec3 p) {
      int best = 0;
      double d = object(p, 0);
      for (int i = 1; i < 5; ++i)
        if (object(p, i) < d) d = object(p, i), best = i;
      return best == 0 ? floor_id : ids[best - 1];
    };
  } else {
    sc.planes.push_back({{0, 0, 0}, {0, 1, 0}, floor_id});
    for (int i = 0; i < 2; ++i) sc.spheres.push_back({sphere_center[i], sphere_radius[i], ids[i]});
    for (int i = 0; i < 2; ++i)
      sc.add_mesh(transformed(make_cube(), translate(cube_center[i]) * scale(Vec3(cube_half[i]))), ids[2 + i]);
  }

  // Orbit at azimuth 25 and elevation 24 degrees, at distance 8 around (0, 0.6, 0).
  double a = radians(25), e = radians(24);
  Vec3 target(0, 0.6, 0), w(std::sin(a) * std::cos(e), std::sin(e), std::cos(a) * std::cos(e));
  s.camera = RayCamera::look_at(target + w * 8, target, {0, 1, 0}, radians(45), aspect);
  return s;
}

SceneSetup cornell_box(double aspect) {
  SceneSetup s;
  Scene& sc = s.scene;
  auto diffuse = [&](Vec3 color) {
    RtMaterial m;
    m.color = color;
    return sc.add_material(m);
  };
  int white = diffuse({0.72, 0.70, 0.64});
  int red = diffuse({0.72, 0.08, 0.055});
  int green = diffuse({0.08, 0.55, 0.17});
  RtMaterial panel;
  panel.color = Vec3(0.0);
  panel.emission = Vec3(8.0, 7.6, 6.8);
  int light = sc.add_material(panel);
  int sphere = diffuse({0.72, 0.70, 0.64}), block = diffuse({0.72, 0.70, 0.64});  // kCornellSphere, kCornellBlock

  // Inside of the box, x in [-2.8, 2.8], y in [0, 4] and z from the back wall at -2.8 to 2.88.
  const double x0 = -2.8, x1 = 2.8, z0 = -2.8, z1 = 2.88, h = 4;
  sc.quads.push_back({{x0, 0, z0}, {0, 0, z1 - z0}, {x1 - x0, 0, 0}, white});  // floor
  sc.quads.push_back({{x0, h, z0}, {x1 - x0, 0, 0}, {0, 0, z1 - z0}, white});  // ceiling
  sc.quads.push_back({{x0, 0, z0}, {x1 - x0, 0, 0}, {0, h, 0}, white});        // back
  sc.quads.push_back({{x0, 0, z0}, {0, h, 0}, {0, 0, z1 - z0}, red});          // left
  sc.quads.push_back({{x1, 0, z0}, {0, 0, z1 - z0}, {0, h, 0}, green});        // right
  // The panel faces cross(edge_u, edge_v) = -y, towards the floor.
  sc.quads.push_back({{-1.05, 3.96, -1.35}, {2.1, 0, 0}, {0, 0, 1.9}, light});
  sc.spheres.push_back({{-1.1, 0.9, 0.35}, 0.9, sphere});
  // The block is turned by -theta, with cos(theta) = 0.94 and sin(theta) = 0.342.
  double theta = std::atan2(0.342, 0.94);
  sc.add_mesh(transformed(make_cube(), translate({1.05, 1.12, -0.55}) * rotate_y(-theta) * scale({0.7, 1.12, 0.7})),
              block);

  double d = 8 * std::max(1.0, 1.05 / aspect);
  Vec3 target(0, 1.9, -0.4);
  s.camera = RayCamera::look_at(target + Vec3(0, 0, d), target, {0, 1, 0}, radians(40), aspect);
  return s;
}

// Top and four sides of a box standing on the floor, turned by angle around the y axis, with
// cross(edge_u, edge_v) pointing outwards.
static void add_box_quads(Scene& sc, Vec3 center, double half_x, double half_z, double height, double angle, int material) {
  Mat4 m = translate(center) * rotate_y(angle);
  auto at = [&](double x, double y, double z) { return transform_point(m, {x, y, z}); };
  // The base counter-clockwise seen from above, so that edge x up points outwards.
  Vec3 base[4] = {at(-half_x, 0, half_z), at(half_x, 0, half_z), at(half_x, 0, -half_z), at(-half_x, 0, -half_z)};
  for (int i = 0; i < 4; ++i) sc.quads.push_back({base[i], base[(i + 1) % 4] - base[i], {0, height, 0}, material});
  Vec3 corner = at(-half_x, height, half_z);
  sc.quads.push_back({corner, at(half_x, height, half_z) - corner, at(-half_x, height, -half_z) - corner, material});
}

SceneSetup cornell_box_quads(double aspect) {
  SceneSetup s = cornell_box(aspect);
  Scene& sc = s.scene;
  sc.spheres.clear();
  sc.meshes.clear();
  add_box_quads(sc, {1.05, 0, 0.45}, 0.8, 0.8, 1.6, radians(-17), kCornellBlock);
  add_box_quads(sc, {-1.1, 0, -1.05}, 0.8, 0.8, 2.7, radians(20), kCornellSphere);
  return s;
}

}  // namespace cg

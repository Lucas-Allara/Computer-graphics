#include "scene.h"

#include <cmath>
#include <stdexcept>

#include "cg/transform.h"

namespace engine {

void Object::place() {
  transform = cg::translate(position) * cg::rotate_y(cg::radians(rotation.y)) * cg::rotate_x(cg::radians(rotation.x)) *
              cg::rotate_z(cg::radians(rotation.z)) * cg::scale(scale);
}

namespace {
int next_version = 0;
}

void Object::rebuild() {
  mesh = build(shape);
  face_materials.clear();
  version = ++next_version;
}

void Object::touch() { version = ++next_version; }

Object make_object(const std::string& name, const Shape& shape, int material, cg::Vec3 position, cg::Vec3 rotation,
                   cg::Vec3 scale) {
  Object o;
  o.name = name, o.shape = shape, o.material = material;
  o.position = position, o.rotation = rotation, o.scale = scale;
  o.place();
  o.rebuild();
  return o;
}

namespace {

Material material(const std::string& name, cg::Vec3 color, double specular, double shininess) {
  Material m;
  m.name = name, m.color = color, m.specular = cg::Vec3(specular), m.shininess = shininess;
  return m;
}

Shape shape(int kind) {
  Shape s;
  s.kind = kind;
  return s;
}

// A large checkered floor that receives shadows, a sun and a camera looking at the middle.
Scene stage(const std::string& name) {
  Scene s;
  s.name = name;
  Material floor = material("floor", {0.62, 0.63, 0.66}, 0.1, 20);
  floor.texture = 1, floor.scale = 50;
  Shape plane = shape(Shape::Plane);
  plane.size = 100, plane.resolution = 50;
  Object o = make_object("ground", plane, s.add_material(floor), cg::Vec3(0.0));
  o.casts_shadow = false;
  s.objects.push_back(o);
  s.lights.push_back({Light::Directional, {3, 5, 4}, {-0.6, -1, -0.45}, {1, 0.96, 0.9}, 2.2});
  s.ambient = cg::Vec3(0.3, 0.33, 0.38);
  return s;
}

Scene showcase() {
  Scene s = stage("showcase");
  Material chrome = material("chrome", {0.75, 0.75, 0.78}, 0.8, 200);
  chrome.mirror = 0.8;
  Material stone = material("marble", {0.92, 0.9, 0.86}, 0.3, 80);
  stone.texture = 3, stone.scale = 4;
  Shape torus = shape(Shape::Torus);
  torus.resolution = 48;
  s.objects.push_back(make_object("Spot", shape(Shape::Model), s.add_material(material("Spot", {0.86, 0.52, 0.32}, 0.35, 60)),
                                  {0, 0.72, 0}, {0, 200, 0}, 0.75));
  s.objects.push_back(make_object("sphere", shape(Shape::Sphere), s.add_material(chrome), {-1.7, 0.55, -0.9}, cg::Vec3(0.0), 0.55));
  s.objects.push_back(make_object("torus", torus, s.add_material(stone), {1.75, 0.7, -0.7}, {90, -30, 0}));
  s.camera.orbit = Orbit::looking({0.6, 2.2, 5.6}, {0, 0.6, -0.3});
  s.camera.focus = s.camera.orbit.distance;
  return s;
}

// One object of every kind of surface but the model and the primitives.
Scene shapes() {
  Scene s = stage("shapes");
  Shape cube = shape(Shape::Cube);
  cube.subdivision = 2;
  Shape balls = shape(Shape::Metaballs);
  balls.balls = 2;
  Shape solid = shape(Shape::Csg);
  solid.operation = 5, solid.offset = cg::Vec3(0.3, 0.45, 0.45), solid.cells = 64;
  Shape torus = shape(Shape::NurbsTorus);
  torus.major = 0.6, torus.minor = 0.25;
  Shape shell = shape(Shape::Seashell);
  shell.resolution = 48;
  Shape patch = shape(Shape::BezierPatch);
  Shape vase = shape(Shape::Revolution);
  vase.profile = {{0, -1}, {0.55, -1}, {0.8, -0.55}, {0.35, 0.15}, {0.28, 0.6}, {0.6, 1}};
  vase.resolution = 48;
  Shape star = shape(Shape::Extrusion);
  star.curve = 3;
  for (int k = 0; k < 10; ++k) {
    double a = cg::radians(90 + 36 * k), r = k % 2 ? 0.45 : 1.0;
    star.profile.push_back({r * std::cos(a), r * std::sin(a)});
  }
  Material grid = material("uv grid", {1, 1, 1}, 0.2, 40);
  grid.texture = 2, grid.scale = 2;
  Material checker = material("checker", {0.9, 0.85, 0.75}, 0.2, 40);
  checker.texture = 1, checker.scale = 0.5;
  Material steel = material("steel", {0.7, 0.72, 0.75}, 0.6, 120);
  steel.mirror = 0.35;
  s.objects.push_back(make_object("cube", cube, s.add_material(material("clay", {0.82, 0.45, 0.35}, 0.2, 30)), {-3.3, 0.5, -1.6}, cg::Vec3(0.0), 0.62));
  s.objects.push_back(make_object("metaballs", balls, s.add_material(material("teal", {0.25, 0.65, 0.7}, 0.5, 90)), {-1.1, 0.6, -1.6}, cg::Vec3(0.0), 0.5));
  s.objects.push_back(make_object("CSG", solid, s.add_material(steel), {1.1, 0.55, -1.6}, {0, 30, 0}, 0.8));
  s.objects.push_back(make_object("NURBS torus", torus, s.add_material(grid), {3.3, 0.85, -1.6}, {90, 0, 0}));
  s.objects.push_back(make_object("seashell", shell, s.add_material(material("shell", {0.95, 0.82, 0.7}, 0.3, 50)), {-3.3, 0.62, 0.9}, {0, 30, 0}, 0.6));
  s.objects.push_back(make_object("Bezier patch", patch, s.add_material(checker), {-1.1, 0.25, 0.9}, cg::Vec3(0.0), 0.7));
  s.objects.push_back(make_object("vase", vase, s.add_material(material("glaze", {0.3, 0.42, 0.85}, 0.5, 120)), {1.1, 0.6, 0.9}, cg::Vec3(0.0), 0.6));
  s.objects.push_back(make_object("star", star, s.add_material(material("gold", {0.92, 0.72, 0.3}, 0.6, 80)), {3.3, 0.47, 0.9}, {90, 0, 0}, 0.55));
  s.camera.orbit = Orbit::looking({0, 4.6, 8.2}, {0, 0.3, -0.3});
  s.camera.focus = s.camera.orbit.distance;
  return s;
}

// Glass, tinted glass and polished metal for the ray tracer, under a sun with a penumbra.
Scene optics() {
  Scene s = stage("optics");
  s.lights[0].radius = cg::radians(1.5);
  Material glass = material("glass", {1, 1, 1}, 0.9, 400);
  glass.transparency = 0.95;
  Material tinted = glass;
  tinted.name = "tinted glass";
  tinted.attenuation = cg::Vec3(0.4, 0.68, 0.95);
  Material gold = material("brushed gold", {0.95, 0.75, 0.35}, 0.6, 80);
  gold.mirror = 0.5, gold.gloss = 0.15;
  Shape sphere = shape(Shape::Sphere);
  sphere.resolution = 48;
  Shape ring = shape(Shape::Torus);
  ring.major = 0.55, ring.minor = 0.18, ring.resolution = 48;
  s.objects.push_back(make_object("Spot", shape(Shape::Model), s.add_material(material("Spot", {0.86, 0.52, 0.32}, 0.35, 60)),
                                  {-0.7, 0.72, -1.5}, {0, 215, 0}, 0.75));
  s.objects.push_back(make_object("glass sphere", sphere, s.add_material(glass), {-0.85, 0.6, 0.55}, cg::Vec3(0.0), 0.6));
  s.objects.push_back(make_object("block", shape(Shape::Cube), s.add_material(tinted), {0.95, 0.455, 0.45}, {0, 35, 0}, 0.45));
  s.objects.push_back(make_object("ring", ring, s.add_material(gold), {1.35, 0.73, -1.3}, {90, -25, 0}));
  s.camera.orbit = Orbit::looking({0.3, 1.9, 5.2}, {0.1, 0.55, -0.4});
  s.camera.focus = s.camera.orbit.distance;
  return s;
}

// The box of Goral et al. (1984) with the measures of cg::cornell_box: a red wall on the left, a
// green one on the right, a sphere, a turned block and a panel under the ceiling that emits
// downwards, the only light.
Scene cornell_box() {
  Scene s;
  s.name = "Cornell box";
  s.environment = 0;
  s.background = cg::Vec3(0.0);
  s.ambient = cg::Vec3(0.25);
  // Display values of the linear colors of the library, all Lambert.
  Material white = material("white", {0.861, 0.850, 0.816}, 0, 10), red = material("red", {0.861, 0.317, 0.268}, 0, 10),
           green = material("green", {0.317, 0.762, 0.447}, 0, 10);
  for (Material* m : {&white, &red, &green}) m->shading = 0;
  Material panel = material("light", {0, 0, 0}, 0, 10);
  panel.emission = cg::Vec3(1.0, 0.98, 0.95), panel.strength = 8;
  const int w = s.add_material(white), r = s.add_material(red), g = s.add_material(green), light = s.add_material(panel);
  const int sphere = s.add_material(material("sphere", {0.861, 0.850, 0.816}, 0.3, 60));
  Shape wall = shape(Shape::Plane);
  wall.resolution = 4;
  // The inside spans x in [-2.8, 2.8], y in [0, 4] and z in [-2.8, 2.88]; a plane is 2 x 2 facing +y.
  s.objects.push_back(make_object("floor", wall, w, {0, 0, 0.04}, cg::Vec3(0.0), cg::Vec3(2.8, 1, 2.84)));
  s.objects.push_back(make_object("ceiling", wall, w, {0, 4, 0.04}, {180, 0, 0}, cg::Vec3(2.8, 1, 2.84)));
  s.objects.push_back(make_object("back", wall, w, {0, 2, -2.8}, {90, 0, 0}, cg::Vec3(2.8, 1, 2)));
  s.objects.push_back(make_object("left", wall, r, {-2.8, 2, 0.04}, {0, 0, -90}, cg::Vec3(2, 1, 2.84)));
  s.objects.push_back(make_object("right", wall, g, {2.8, 2, 0.04}, {0, 0, 90}, cg::Vec3(2, 1, 2.84)));
  s.objects.push_back(make_object("panel", wall, light, {0, 3.96, -0.4}, {180, 0, 0}, cg::Vec3(1.05, 1, 0.95)));
  // Nothing stands between the walls and the panel, and the shadow map of the raster then frames
  // only the sphere and the block.
  for (Object& o : s.objects) o.casts_shadow = false;
  Shape round = shape(Shape::Sphere);
  round.resolution = 48;
  s.objects.push_back(make_object("sphere", round, sphere, {-1.1, 0.9, 0.35}, cg::Vec3(0.0), 0.9));
  s.objects.push_back(make_object("block", shape(Shape::Cube), w, {1.05, 1.12, -0.55}, {0, -20, 0}, cg::Vec3(0.7, 1.12, 0.7)));
  s.camera.orbit = Orbit::looking({0, 1.9, 7.6}, {0, 1.9, -0.4});
  s.camera.focus = s.camera.orbit.distance;
  return s;
}

}  // namespace

cg::Vec3 Scene::sun() const {
  for (const Light& l : lights)
    if (l.type == Light::Directional) return -cg::normalize(l.direction);
  return cg::normalize(cg::Vec3(0.6, 1, 0.45));
}

Bounds Scene::bounds(bool casters_only) const {
  Bounds b;
  for (const Object& o : objects) {
    if (!o.visible || (casters_only && !o.casts_shadow) || o.mesh.positions.empty()) continue;
    cg::Vec3 lo(1e30), hi(-1e30);
    for (cg::Vec3 p : o.mesh.positions) lo = cg::min(lo, p), hi = cg::max(hi, p);
    for (int i = 0; i < 8; ++i) {
      cg::Vec3 p = cg::transform_point(o.transform, {i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z});
      b.lo = cg::min(b.lo, p), b.hi = cg::max(b.hi, p);
    }
  }
  return b;
}

std::vector<std::string> scene_names() { return {"showcase", "shapes", "optics", "Cornell box"}; }

Scene make_scene(const std::string& name) {
  if (name == "showcase") return showcase();
  if (name == "shapes") return shapes();
  if (name == "optics") return optics();
  if (name == "Cornell box") return cornell_box();
  throw std::runtime_error("unknown scene " + name);
}

}  // namespace engine

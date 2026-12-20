// The scene that every renderer of the engine draws: objects with a mesh, a transformation and a
// material, lights, an environment and a camera.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "app.h"
#include "cg/math.h"
#include "cg/mesh.h"
#include "shapes.h"

namespace engine {

// Colors are edited as display values and the renderers work with linear ones, c^2.2.
inline cg::Vec3 linear(cg::Vec3 c) {
  return {std::pow(std::max(c.x, 0.0), 2.2), std::pow(std::max(c.y, 0.0), 2.2), std::pow(std::max(c.z, 0.0), 2.2)};
}

struct Material {
  std::string name;
  cg::Vec3 color{0.8};
  cg::Vec3 specular{0.3};  // ks of the Phong and Blinn-Phong terms
  double shininess = 60;
  int shading = 2;         // Lambert, Phong, Blinn-Phong, toon, cool to warm
  int bands = 4;           // of the toon model
  int texture = 0;         // none, checkerboard, uv grid, marble
  int mapping = 0;         // texture coordinates of the mesh, planar, spherical, cylindrical
  double scale = 1;        // of the texture coordinates, or of the space of a solid texture
  double bump = 0;         // strength of the normal map
  double mirror = 0;       // km, the share of the reflected environment
  // Ray tracing. gloss is the side of the square that perturbs the reflected rays (FCG 13.4.4),
  // and a transparent material refracts with its index and keeps attenuation^s of the light that
  // crosses a distance s inside it (Beer's law, FCG 13.1).
  double gloss = 0;
  double transparency = 0;  // kt
  double ior = 1.5;
  cg::Vec3 attenuation{1.0};
  // Path tracing. A material that emits is a light, of radiance emission times strength in the
  // pattern cos^(exponent - 1) of a nondiffuse luminaire (FCG 23.3.3), 1 for a diffuse one. The
  // other materials reflect with the BRDF of Lambert, the coupled model with the normal
  // reflectance r0 of its polish, or Ashikhmin-Shirley with rs and the exponents nu and nv (FCG 24).
  cg::Vec3 emission{1.0};
  double strength = 0;
  double exponent = 1;
  int brdf = 0;  // Lambert, coupled, Ashikhmin-Shirley
  double r0 = 0.05;
  cg::Vec3 rs{0.05};
  double nu = 100, nv = 100;
};

struct Object {
  std::string name;
  Shape shape;
  int material = 0;
  cg::Vec3 position, rotation;  // rotation in degrees about x, y and z
  cg::Vec3 scale{1.0};
  bool visible = true;
  bool casts_shadow = true;  // a floor only receives them
  cg::Vec3 motion{0.0};      // displacement over the shutter interval, for motion blur
  cg::Mesh mesh;
  std::vector<int> face_materials;  // per triangle, -1 for the material of the object
  cg::Mat4 transform;               // T Ry Rx Rz S
  int version = 0;                  // new whenever the mesh or its materials change

  void place();
  // A new mesh from the shape, which drops the materials of the faces.
  void rebuild();
  // A new version after the materials of the faces changed.
  void touch();
};

Object make_object(const std::string& name, const Shape& shape, int material, cg::Vec3 position,
                   cg::Vec3 rotation = cg::Vec3(0.0), cg::Vec3 scale = cg::Vec3(1.0));
inline Object make_object(const std::string& name, const Shape& shape, int material, cg::Vec3 position, cg::Vec3 rotation,
                          double scale) {
  return make_object(name, shape, material, position, rotation, cg::Vec3(scale));
}

struct Light {
  enum Type { Directional, Point };
  int type = Point;
  cg::Vec3 position{3, 5, 4};      // point lights
  cg::Vec3 direction{-1, -2, -1};  // directional lights, the direction the light travels
  cg::Vec3 color{1.0};
  double intensity = 1;
  // Area of the light for the ray tracer, so that shadows get a penumbra: the side of a square
  // facing down at a point light, and the angular radius of the disk of a directional one.
  double size = 0, radius = 0;
};

struct Camera {
  Orbit orbit;
  double fovy = cg::radians(40);
  int projection = 0;  // perspective, orthographic
  // Depth of field of the ray tracer (FCG 13.4.3): the side of a square lens, 0 for a pinhole, and
  // the distance of the plane in focus.
  double aperture = 0, focus = 6;
};

struct Bounds {
  cg::Vec3 lo{1e30}, hi{-1e30};
  bool empty() const { return lo.x > hi.x; }
  cg::Vec3 center() const { return (lo + hi) * 0.5; }
  double radius() const { return cg::length(hi - lo) * 0.5; }
};

struct Scene {
  std::string name;
  std::vector<Object> objects;
  std::vector<Material> materials;
  std::vector<Light> lights;
  cg::Vec3 ambient{0.08};
  cg::Vec3 background{0.06, 0.07, 0.09};
  int environment = 1;  // the background color, a sky with a sun
  Camera camera;

  int add_material(const Material& m) {
    materials.push_back(m);
    return int(materials.size()) - 1;
  }
  // Towards the sun of the sky, the first directional light.
  cg::Vec3 sun() const;
  // Box of the visible objects in world coordinates, or only of those that cast shadows.
  Bounds bounds(bool casters_only = false) const;
};

// The scenes the engine starts from, by name.
std::vector<std::string> scene_names();
Scene make_scene(const std::string& name);

}  // namespace engine

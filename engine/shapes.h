// Where the meshes of the objects come from: model files, primitives, parametric surfaces,
// implicit surfaces meshed by marching cubes, and surfaces swept by a profile curve. A shape keeps
// its parameters, so that the panel can change them and build the mesh again.
#pragma once

#include <string>
#include <vector>

#include "cg/math.h"
#include "cg/mesh.h"
#include "params.h"

namespace engine {

struct Shape {
  enum Kind { Model, Cube, Sphere, Torus, Plane, BezierPatch, NurbsTorus, Seashell, Metaballs, Csg, Revolution, Extrusion };
  int kind = Sphere;
  int model = 0;                     // among model_files()
  int subdivision = 0;               // steps of Catmull-Clark, for models and the cube
  int resolution = 32;               // cells across a parametric surface, or around a swept one
  double size = 1;                   // half side of a plane
  double major = 0.5, minor = 0.2;   // radii of the tori
  double bulge = 1.6;                // height of the four inner points of the Bezier patch
  int balls = 0;                     // two, one, a cluster, a ring
  int kernel = 0;                    // Wyvill, Blinn, metaball, soft object
  double level = 0.35;               // of the field of the balls
  int a = 2, b = 0, operation = 3;   // shapes and operator of the CSG node
  cg::Vec3 offset{0.55, 0.25, 0.2};  // of shape b
  double blend = 0.35, alpha = 0;    // width of the smooth operators, alpha of the R-functions
  int deformation = 0;               // none, twist, bend
  double amount = 1.2;
  int cells = 48;                    // of the grid of marching cubes, per axis
  int curve = 1;                     // Bezier, B-spline, NURBS, cardinal, natural cubic
  std::vector<cg::Vec2> profile;     // control points in [-1.2, 1.2]^2
  double weight = 2, tension = 0;    // of the inner NURBS points, of the cardinal spline
  double depth = 0.6;                // of an extrusion
};

// The .obj, .off and .stl files under assets/.
const std::vector<std::string>& model_files();

cg::Mesh build(const Shape& s);
// The parameters of the kind of the shape, all of which change its mesh.
std::vector<Param> shape_params(Shape& s);
// The profile of a swept shape sampled along its curve; an extrusion closes it.
std::vector<cg::Vec2> profile_curve(const Shape& s);
// Control points of the profile dragged in a square that maps [-1.2, 1.2]^2, with the curve drawn
// through them; true when the profile changed.
bool profile_editor(Shape& s);

}  // namespace engine

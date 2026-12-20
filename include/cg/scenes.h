// Reference scenes for the tracers of the library, which the tests render.
#pragma once

#include "cg/raytrace.h"

namespace cg {

struct SceneSetup {
  Scene scene;
  RayCamera camera;
};

// A checkered floor with two spheres and two cubes, lit by a point light, with a sky
// colored background and every surface reflecting km = 0.35. With as_sdf the whole scene is one
// signed distance field intersected by sphere tracing, and otherwise the
// spheres and the floor are analytic and the cubes are triangle meshes, so both versions render
// the same image.
SceneSetup spheres_and_cubes(double aspect, bool as_sdf);

// The Cornell box (Goral et al. 1984), open towards the camera with a red wall on the left, a green wall on the right, a
// sphere, a rotated block and a panel in the ceiling that emits downwards. All the walls are
// quads, so the light can be sampled directly.
SceneSetup cornell_box(double aspect);

// Index of the material of the sphere and of the block of cornell_box, to change them.
constexpr int kCornellSphere = 4, kCornellBlock = 5;

// The same box with a short and a tall block made of quads in place of the sphere and the mesh,
// the scene of the particle tracer of FCG 23.1, which stores light only on quads. The material of
// the panel is kCornellLight.
SceneSetup cornell_box_quads(double aspect);
constexpr int kCornellLight = 3;

}  // namespace cg

// Illumination models (FCG chapter 10) and environment lookups for reflection mapping.
#pragma once

#include <vector>

#include "cg/image.h"
#include "cg/math.h"

namespace cg {

struct Material {
  Vec3 ka{0.1}, kd{0.7}, ks{0.3};
  double shininess = 32;  // the exponent alpha of the specular term
};

enum class LightType { Directional, Point, Spot };

struct Light {
  LightType type = LightType::Directional;
  Vec3 position;              // point and spot lights
  Vec3 direction{0, 0, 1};    // towards the light for a directional light, along the beam for a spot
  Vec3 intensity{1.0};
  double spot_cos_cutoff = 0.9;  // cosine of the half angle of the cone
  double spot_exponent = 8;      // falloff from the axis of the cone towards its border
  bool attenuate = false;        // 1 / d^2 falloff for point and spot lights
};

// Direction from p towards the light and the intensity that arrives at p.
struct LightSample {
  Vec3 l;
  Vec3 intensity;
  double distance;
};
LightSample sample_light(const Light& light, Vec3 p);

enum class Specular { Phong, BlinnPhong };

// Diffuse and specular contribution of one light, with all vectors unit length. n is the normal,
// l points towards the light and v towards the camera, and
// C = I max(0, cos theta) (Kd + Ks max(0, cos sigma)^alpha / cos theta), with sigma the angle
// between the reflection r of l and v (Phong) or between n and the half vector h (Blinn-Phong).
// A light behind the surface contributes nothing.
Vec3 phong_term(const Material& m, Vec3 n, Vec3 l, Vec3 v, Vec3 intensity, Specular model);

// Ambient term plus phong_term over every light, for a point p seen from eye.
Vec3 illuminate(const Material& m, Vec3 p, Vec3 n, Vec3 eye, const std::vector<Light>& lights,
                Vec3 ambient, Specular model);

// Non-photorealistic models. Toon shading quantizes the diffuse term into bands and makes the
// highlight binary. Cool-to-warm shading (Gooch et al. 1998, FCG 10.3.2) blends from a cool color
// where the normal faces away from the light to a warm one where it faces it, with the warmth
// kw = (1 + n.l) / 2 and c = kw warm + (1 - kw) cool. The default colors are the ones FCG suggests.
// FCG notes that it needs silhouettes to read well, see feature_edges in mesh.h.
Vec3 toon(const Material& m, Vec3 n, Vec3 l, Vec3 v, int bands);
Vec3 gooch(Vec3 n, Vec3 l, Vec3 cool = Vec3(0.4, 0.4, 0.7), Vec3 warm = Vec3(0.8, 0.6, 0.6));

// Direction to equirectangular coordinates, u from the azimuth and v from the polar angle, with
// +Y up and v = 0 at the top, and the bilinear lookup of an environment image.
Vec2 direction_to_equirect(Vec3 d);
Vec3 sample_equirect(const Image& env, Vec3 d);
// A procedural environment with a sky gradient, a sun and a checkered ground, for reflections.
// sky_color is its color in a direction, and sky_environment stores it as an equirectangular image.
Vec3 sky_color(Vec3 direction, Vec3 sun_direction);
Image sky_environment(int width, int height, Vec3 sun_direction);

}  // namespace cg

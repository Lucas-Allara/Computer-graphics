// The rendering equation and path tracing, and the global illumination of FCG
// chapter 23, particle tracing, spherical luminaires and nondiffuse luminaires, with the reflection
// models of FCG chapter 24.
//
// The light leaving a point is the integral over the hemisphere of the incoming light times the
// BRDF times the cosine, L_o = int L_i f_r cos(theta) dw. Monte Carlo estimates it with random
// directions, L_o ~ (1/N) sum L_i f_r cos(theta_i) / pdf(w_i), and path tracing takes N = 1 at
// every bounce and averages many paths per pixel instead.
#pragma once

#include <cstdint>
#include <functional>

#include "cg/raytrace.h"

namespace cg {

enum class HemisphereSampling {
  Uniform,  // the same density over the whole hemisphere, pdf = 1 / (2 pi)
  Cosine    // more directions near the normal, where cos(theta) is larger, pdf = cos(theta) / pi
};

// Direction in the hemisphere around the unit normal n from two uniform numbers. The height over
// the hemisphere, the z coordinate in a frame with z = n, is u1 for uniform sampling and sqrt(u1)
// for cosine sampling, and the angle around n is 2 pi u2.
Vec3 sample_hemisphere(Vec3 n, double u1, double u2, HemisphereSampling s);
double hemisphere_pdf(Vec3 n, Vec3 d, HemisphereSampling s);

// Spherical luminaire (FCG 23.3.2). Picking points uniformly on the sphere wastes the ones on its
// back and leaves cos(theta') to vary a lot, so the direction is drawn instead uniformly in the
// cone the sphere subtends from x, cos(alpha) = 1 - u1 + u1 cos(alpha_max) with
// sin(alpha_max) = R / |x - c|, and phi = 2 pi u2 around w = (c - x) / |c - x|. pdf is its density
// in solid angle, 1 / (2 pi (1 - cos(alpha_max))). Returns false when x is inside the sphere.
bool sample_sphere_cone(Vec3 x, Vec3 center, double radius, double u1, double u2, Vec3& direction, double& pdf);

// Pattern of a nondiffuse luminaire (FCG 23.3.3), (e + 1) / 2 cos^(e - 1)(theta'), by which the
// emission of the material is multiplied. It is 1 for e = 1, and zero behind the luminaire.
double emission_pattern(double exponent, double cos_theta);

struct PathOptions {
  int max_bounces = 6;
  HemisphereSampling sampling = HemisphereSampling::Cosine;
  // Direct light sampling. At every diffuse bounce a point on each emissive quad and sphere is
  // sampled and joined to the path with a shadow ray, and paths that hit a light after a diffuse
  // bounce no longer add its emission, so the light is not counted twice. This splits L_o into the
  // sum over the lights plus the integral of the indirect light. Only quads and
  // spheres are sampled, so with this option every emitter of the scene has to be one of them, and
  // emissive spheres are sampled at their center at time 0.
  bool next_event = false;
  // Points on spherical luminaires from the cone they subtend, or with false uniformly over the
  // whole sphere, the area sampling of FCG eq. 23.6.
  bool sphere_cone = true;
  double epsilon = 1e-4;
};

// One path from the camera. A diffuse bounce multiplies the weight of the path by
// f_r cos(theta) / pdf with the Lambert BRDF f_r = color / pi. Mirrors and glass (the mirror and
// transparency fields of the material) reflect or refract specularly. The path ends when it hits a
// light, leaves the scene, which then returns its background, or runs out of bounces, and a path
// that ends without reaching a light contributes zero.
// The coupled model reflects as a mirror with probability Rf(theta_o), the weight of its mirror
// term, and otherwise bounces with cosine density off the matte term. Ashikhmin-Shirley picks the
// half vector of its lobe or a cosine direction with probability 1/2 each (only the lobe when Rd is
// zero) and divides by the mixture of both densities, and a direction below the surface ends the
// path, the energy the model loses.
Vec3 trace_path(const Scene& scene, Ray ray, Rng& rng, const PathOptions& o);

// Running mean, new = old + (sample - old) / (count + 1), which equals the average of all
// count + 1 samples without storing them.
Vec3 accumulate(Vec3 mean, Vec3 sample, int previous_count);

// One sample per pixel and pass, jittered inside the pixel, averaged over spp passes. Returns
// linear radiance. progress, if given, is called after every pass with the passes done and the
// current mean.
Image render_path(const Scene& scene, const RayCamera& cam, int width, int height, int spp,
                  const PathOptions& o, uint64_t seed = 1,
                  const std::function<void(int, const Image&)>& progress = {});

// Particle tracing for Lambertian scenes (FCG 23.1). Every quad of the scene holds a texture of the
// radiance that leaves it, with n_t texels over its area A. Particles leave the emissive quads with
// a density proportional to the power of each one, from a uniform point and in a direction with the
// density of its emission pattern, carrying the power of the light. Each hit on a quad of
// reflectance R adds n_t R phi / (pi A) to the texel it lands on, and the particle goes on with
// probability p = 1/2, in a cosine direction and with power R phi / p, or is absorbed. Objects that
// are not quads absorb the particles, and both sides of a quad share its texture. Once traced, the
// textures give the radiance seen from any viewpoint with no more work.
class ParticleTracer {
 public:
  // About texels_per_unit texels per unit of length along each edge of every quad.
  ParticleTracer(const Scene& scene, double texels_per_unit);
  // Adds particles to the textures. With indirect_only the first hit of each particle is not
  // stored, so the textures keep the light that bounced at least once and the direct light is left
  // to shadow rays (FCG 23.3).
  void trace(long particles, uint64_t seed, bool indirect_only = false);
  // Radiance leaving quad q at point p, the texel of the point plus its emission.
  Vec3 radiance(int q, Vec3 p) const;
  // The textures seen through the camera, with samples jittered rays per pixel. With direct the
  // direct light of each hit is added with one shadow ray per emissive quad and sample.
  Image render(const RayCamera& cam, int width, int height, int samples, bool direct = false, uint64_t seed = 1) const;
  long particles() const { return particles_; }

 private:
  struct Texture {
    int nu, nv;
    std::vector<Vec3> sum;  // per texel, divided by the particles traced on lookup
  };
  bool first_quad(const Ray& r, int& q, double& t, double& s, double& u) const;
  const Scene& scene_;
  std::vector<Texture> textures_;
  long particles_ = 0;
};

// From radiance to display values, 1 - exp(-exposure L), which takes [0, inf) to
// [0, 1), raised to 1 / gamma.
Image tonemap(const Image& radiance, double exposure, double gamma = 2.2);

}  // namespace cg

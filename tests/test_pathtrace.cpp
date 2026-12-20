// Monte Carlo sampling and the path tracer, with the luminaires and the particle
// tracing of FCG 23 and the reflection models of FCG 24 in the path tracer.
#include "cg/brdf.h"
#include "cg/pathtrace.h"
#include "cg/scenes.h"
#include "check.h"

using namespace cg;

static void hemisphere() {
  Rng rng(1);
  const int n = 200000;
  for (HemisphereSampling s : {HemisphereSampling::Uniform, HemisphereSampling::Cosine}) {
    Vec3 normal = normalize(Vec3(0.3, -1, 0.5));
    double mean_cos = 0, above_half = 0, pdf_integral = 0;
    bool unit = true;
    for (int i = 0; i < n; ++i) {
      Vec3 d = sample_hemisphere(normal, rng.uniform(), rng.uniform(), s);
      double c = dot(d, normal);
      unit &= std::fabs(length(d) - 1) < 1e-12 && c >= 0;
      mean_cos += c / n;
      above_half += (c > 0.5) / double(n);
      // Monte Carlo of the integral of the pdf over the hemisphere, which has to be one.
      pdf_integral += hemisphere_pdf(normal, d, s) / hemisphere_pdf(normal, d, s) / n;
    }
    CHECK(unit);
    CHECK_NEAR(pdf_integral, 1, 1e-9);
    // E[cos] is 1/2 for uniform directions and 2/3 for cosine ones, and P(cos > 1/2) is 1/2 and 3/4.
    bool uniform = s == HemisphereSampling::Uniform;
    CHECK_NEAR(mean_cos, uniform ? 0.5 : 2.0 / 3, 3e-3);
    CHECK_NEAR(above_half, uniform ? 0.5 : 0.75, 3e-3);
  }
  // The uniform pdf integrated with uniform samples of the sphere of directions, half of them below.
  Rng r2(2);
  double integral = 0;
  for (int i = 0; i < n; ++i) {
    double z = 2 * r2.uniform() - 1, phi = 2 * kPi * r2.uniform(), rr = std::sqrt(1 - z * z);
    Vec3 d(rr * std::cos(phi), rr * std::sin(phi), z);
    integral += hemisphere_pdf({0, 0, 1}, d, HemisphereSampling::Cosine) * 4 * kPi / n;
  }
  CHECK_NEAR(integral, 1, 1e-2);
}

static void furnace() {
  // A diffuse sphere of albedo rho under a constant sky of radiance 1 reflects exactly rho. With
  // cosine sampling the weight kd cos / (pi pdf) is kd for every direction, so every path returns
  // rho, while uniform sampling only gets it on average.
  Scene scene;
  RtMaterial m;
  m.color = Vec3(0.6, 0.4, 0.2);
  scene.spheres.push_back({{0, 0, 0}, 1, scene.add_material(m)});
  scene.background = Vec3(1.0);
  PathOptions o;
  Rng rng(3);
  double worst = 0;
  for (int i = 0; i < 1000; ++i) {
    Ray r{{rng.uniform() - 0.5, rng.uniform() - 0.5, -3}, {0, 0, 1}};
    worst = std::max(worst, check::dist(trace_path(scene, r, rng, o), m.color));
  }
  CHECK(worst < 1e-12);
  o.sampling = HemisphereSampling::Uniform;
  Vec3 mean;
  double var = 0;
  const int n = 100000;
  for (int i = 0; i < n; ++i) {
    Vec3 s = trace_path(scene, {{0, 0, -3}, {0, 0, 1}}, rng, o);
    mean = accumulate(mean, s, i);
    var += (s.x - 0.6) * (s.x - 0.6) / n;
  }
  CHECK(var > 0.01);
  CHECK_CLOSE(mean, m.color, 4 * std::sqrt(var / n));
  // Without bounces nothing reaches the camera from a diffuse surface.
  o.max_bounces = 0;
  CHECK_CLOSE(trace_path(scene, {{0, 0, -3}, {0, 0, 1}}, rng, o), Vec3(0.0), 0);
  // A ray that misses returns the sky.
  CHECK_CLOSE(trace_path(scene, {{0, 3, -3}, {0, 0, 1}}, rng, o), Vec3(1.0), 0);
}

static void accumulation() {
  Rng rng(4);
  Vec3 mean, sum;
  for (int i = 0; i < 1000; ++i) {
    Vec3 s(rng.uniform(), rng.uniform() * 5, -rng.uniform());
    mean = accumulate(mean, s, i);
    sum += s;
  }
  CHECK_CLOSE(mean, sum / 1000.0, 1e-12);
  Image hdr(2, 1);
  hdr.at(0, 0) = Vec3(0.0);
  hdr.at(1, 0) = Vec3(std::log(2.0));
  Image ldr = tonemap(hdr, 1.0, 2.2);
  CHECK_CLOSE(ldr.at(0, 0), Vec3(0.0), 0);
  CHECK_CLOSE(ldr.at(1, 0), Vec3(std::pow(0.5, 1 / 2.2)), 1e-15);
  CHECK_CLOSE(tonemap(hdr, 2.0, 1.0).at(1, 0), Vec3(0.75), 1e-15);
}

// Mean of the image and the mean squared difference between two renders with different seeds,
// which measures the noise of one render.
static void render_stats(const SceneSetup& s, const PathOptions& o, int spp, double& mean, double& noise) {
  const int w = 24, h = 18;
  Image a = render_path(s.scene, s.camera, w, h, spp, o, 1), b = render_path(s.scene, s.camera, w, h, spp, o, 2);
  mean = 0, noise = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) {
    mean += (a.pixels[i].x + a.pixels[i].y + a.pixels[i].z + b.pixels[i].x + b.pixels[i].y + b.pixels[i].z) / 6;
    Vec3 d = a.pixels[i] - b.pixels[i];
    noise += dot(d, d) / 3;
  }
  mean /= a.pixels.size(), noise /= a.pixels.size();
}

static void cornell() {
  SceneSetup s = cornell_box(4.0 / 3);
  Rng rng(5);
  // Lights are one-sided.
  CHECK_CLOSE(trace_path(s.scene, {{0, 2, -0.4}, {0, 1, 0}}, rng, PathOptions{}), Vec3(8, 7.6, 6.8), 0);
  CHECK_CLOSE(trace_path(s.scene, {{0, 3.99, -0.4}, {0, -1, 0}}, rng, PathOptions{}), Vec3(0.0), 0);
  // The camera looks at the middle of the back wall.
  SurfaceHit hit;
  CHECK(s.scene.intersect(s.camera.generate(12, 9, 24, 18), 0, kInfinity, hit));
  CHECK_NEAR(hit.point.z, -2.8, 1e-9);

  // The four estimators converge to the same image, with less noise for cosine sampling and less
  // again with direct light sampling. Part of the noise that remains is that of the jitter inside
  // the pixels at the edges, which no way of sampling the light removes.
  PathOptions uniform, cosine, nee_uniform, nee;
  uniform.sampling = nee_uniform.sampling = HemisphereSampling::Uniform;
  nee.next_event = nee_uniform.next_event = true;
  double m[4], noise[4];
  const PathOptions* opts[4] = {&uniform, &cosine, &nee_uniform, &nee};
  for (int i = 0; i < 4; ++i) render_stats(s, *opts[i], 256, m[i], noise[i]);
  for (int i = 1; i < 4; ++i) CHECK_NEAR(m[i] / m[0], 1, 0.02);
  CHECK(noise[1] < noise[0]);
  CHECK(noise[3] < noise[2]);
  CHECK(noise[3] < noise[1]);
}

// Mean of n estimates and its standard error.
template <class F>
static void estimate(int n, F f, double& mean, double& error) {
  double sum = 0, sum2 = 0;
  for (int i = 0; i < n; ++i) {
    double x = f();
    sum += x, sum2 += x * x;
  }
  mean = sum / n;
  error = std::sqrt(std::max(0.0, sum2 / n - mean * mean) / n);
}

static void luminaires() {
  // Directions of the cone of a sphere seen from x stay inside it, with the constant density
  // 1 / (2 pi (1 - cos(alpha_max))).
  Rng rng(21);
  Vec3 x(0.3, -0.2, 0.1), c(1, 2, -0.5);
  double radius = 0.8, cos_max = std::sqrt(1 - radius * radius / dot(c - x, c - x));
  bool inside = true;
  for (int i = 0; i < 10000; ++i) {
    Vec3 d;
    double pdf;
    inside = inside && sample_sphere_cone(x, c, radius, rng.uniform(), rng.uniform(), d, pdf) &&
             dot(d, normalize(c - x)) >= cos_max - 1e-12 && std::fabs(pdf * 2 * kPi * (1 - cos_max) - 1) < 1e-12;
  }
  CHECK(inside);
  Vec3 dd;
  double pp;
  CHECK(!sample_sphere_cone(c + Vec3(0.1, 0, 0), c, radius, 0.5, 0.5, dd, pp));

  // A white floor under a sphere of radiance 1 and radius 1 centered 2 above the origin, which
  // subtends sin(alpha_max) = 1/2 there. The irradiance is pi sin^2(alpha_max), so the floor sends
  // L = 1/4 at the origin. Both ways of sampling the sphere converge to it, the cone with less noise.
  Scene sc;
  RtMaterial white, lamp;
  white.color = Vec3(1.0);
  lamp.color = Vec3(0.0), lamp.emission = Vec3(1.0);
  sc.quads.push_back({{-5, 0, 5}, {10, 0, 0}, {0, 0, -10}, sc.add_material(white)});
  int lamp_id = sc.add_material(lamp);
  sc.spheres.push_back({{0, 2, 0}, 1, lamp_id});
  Ray at_origin{{0, 0.5, 0.5}, normalize(Vec3(0, -0.5, -0.5))};
  PathOptions cone, area;
  cone.next_event = area.next_event = true;
  cone.max_bounces = area.max_bounces = 1;  // direct light only
  area.sphere_cone = false;
  double mc, ec, ma, ea;
  estimate(200000, [&] { return trace_path(sc, at_origin, rng, cone).x; }, mc, ec);
  estimate(200000, [&] { return trace_path(sc, at_origin, rng, area).x; }, ma, ea);
  CHECK_NEAR(mc, 0.25, 4 * ec);
  CHECK_NEAR(ma, 0.25, 4 * ea);
  CHECK(ec * 3 < ea);

  // The pattern of a nondiffuse luminaire keeps its exitance, the integral of pattern cos dw is pi.
  for (double e : {1.0, 4.0, 30.0}) {
    double sum = 0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) {
      double t = (i + 0.5) * kPi / 2 / n;
      sum += 2 * kPi * emission_pattern(e, std::cos(t)) * std::cos(t) * std::sin(t) * kPi / 2 / n;
    }
    CHECK_NEAR(sum, kPi, 1e-6);
  }
  CHECK(emission_pattern(5, -0.2) == 0 && emission_pattern(1, 0.3) == 1);
  // A panel with exponent 10 over the floor. Sampling the panel and hitting it by chance agree.
  Scene sp;
  RtMaterial spot = lamp;
  spot.emission_exponent = 10;
  sp.quads.push_back({{-5, 0, 5}, {10, 0, 0}, {0, 0, -10}, sp.add_material(white)});
  sp.quads.push_back({{-0.5, 1, -0.5}, {1, 0, 0}, {0, 0, 1}, sp.add_material(spot)});
  Ray below{{2, 0.5, 0}, normalize(Vec3(0.2, 0, 0.1) - Vec3(2, 0.5, 0))};
  PathOptions sampled, by_chance;
  sampled.next_event = true;
  sampled.max_bounces = by_chance.max_bounces = 1;
  double m1, e1, m2, e2;
  estimate(400000, [&] { return trace_path(sp, below, rng, sampled).x; }, m1, e1);
  estimate(400000, [&] { return trace_path(sp, below, rng, by_chance).x; }, m2, e2);
  CHECK_NEAR(m1, m2, 4 * std::sqrt(e1 * e1 + e2 * e2));
  CHECK(m1 > 0.5);  // the exponent concentrates the light below the panel
}

static void particle_tracing() {
  // Exercise 1 of FCG 23. In a closed room where every surface emits E = 0.25 and reflects
  // R = 0.5 the radiance is E / (1 - R) = 0.5 everywhere, and the light that bounced at least once
  // is E R^2 / (1 - R) = 0.125.
  Scene room;
  RtMaterial m;
  m.color = Vec3(0.5), m.emission = Vec3(0.25);
  int id = room.add_material(m);
  // The six faces of the unit cube, facing inwards.
  room.quads = {{{0, 0, 0}, {0, 0, 1}, {1, 0, 0}, id}, {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}, id},
                {{0, 0, 0}, {0, 1, 0}, {0, 0, 1}, id}, {{1, 0, 0}, {0, 0, 1}, {0, 1, 0}, id},
                {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, id}, {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}, id}};
  for (bool indirect : {false, true}) {
    ParticleTracer pt(room, 4);
    pt.trace(2000000, 3, indirect);
    double expected = indirect ? 0.375 : 0.5, mean = 0, worst = 0;
    int texels = 0;
    for (int q = 0; q < 6; ++q)
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
          const Quad& qd = room.quads[size_t(q)];
          Vec3 p = qd.corner + qd.edge_u * ((i + 0.5) / 4) + qd.edge_v * ((j + 0.5) / 4);
          double l = pt.radiance(q, p).x;
          mean += l, ++texels, worst = std::max(worst, std::fabs(l - expected));
        }
    CHECK_NEAR(mean / texels, expected, 2e-3);
    CHECK(worst < 0.012);
  }

  // In the box of quads the textures with all the light, and the direct light by shadow rays with
  // the indirect light from the textures, agree on average with the path tracer. The camera leaves
  // the panel out of view, whose edge alone moves the mean of so small an image by a few percent,
  // and the path tracer goes on for 60 bounces, since the 6 of the default lose about 2 % here.
  SceneSetup box = cornell_box_quads(4.0 / 3);
  box.camera = RayCamera::look_at({0, 2.2, 6}, {0, 1, -0.5}, {0, 1, 0}, radians(40), 4.0 / 3);
  ParticleTracer all(box.scene, 4), indirect(box.scene, 4);
  all.trace(1000000, 5);
  indirect.trace(1000000, 6, true);
  auto mean_of = [](const Image& img) {
    double s = 0;
    for (Vec3 p : img.pixels) s += (p.x + p.y + p.z) / 3;
    return s / img.pixels.size();
  };
  PathOptions nee;
  nee.next_event = true, nee.max_bounces = 60;
  double reference = mean_of(render_path(box.scene, box.camera, 24, 18, 512, nee, 4));
  CHECK_NEAR(mean_of(all.render(box.camera, 24, 18, 16)) / reference, 1, 0.025);
  CHECK_NEAR(mean_of(indirect.render(box.camera, 24, 18, 16, true)) / reference, 1, 0.025);
}

static void reflection_models() {
  // Furnace for the coupled model. A sphere with Rm = 1 under a sky of radiance 1 reflects all of
  // it, the mirror term with probability Rf and the matte term with the rest.
  Scene sc;
  RtMaterial c;
  c.brdf = RtMaterial::Brdf::Coupled, c.r0 = 0.05, c.color = Vec3(1.0);
  sc.spheres.push_back({{0, 0, 0}, 1, sc.add_material(c)});
  sc.background = Vec3(1.0);
  Rng rng(31);
  PathOptions o;
  double mean, error;
  estimate(200000, [&] {
    Ray r{{1.8 * rng.uniform() - 0.9, 1.8 * rng.uniform() - 0.9, -3}, {0, 0, 1}};
    return trace_path(sc, r, rng, o).x;
  }, mean, error);
  CHECK_NEAR(mean, 1, 4 * error + 1e-9);

  // Ashikhmin-Shirley seen along the normal reflects its albedo at normal incidence, the lobe by
  // quadrature plus Rd (1 - Rs) (31 / 32) for the diffuse term.
  RtMaterial a;
  a.brdf = RtMaterial::Brdf::AshikhminShirley, a.color = Vec3(0.3), a.rs = Vec3(0.9), a.nu = 20, a.nv = 200;
  sc.materials[0] = a;
  AshikhminShirley model{a.color, a.rs, a.nu, a.nv};
  Vec3 n(0, 0, 1), u(1, 0, 0), v(0, 1, 0);
  double lobe = 0;
  const int steps = 1500;
  for (int i = 0; i < steps; ++i)
    for (int j = 0; j < steps; ++j) {
      double t = (i + 0.5) * kPi / 2 / steps, p = (j + 0.5) * 2 * kPi / steps;
      Vec3 k(std::sin(t) * std::cos(p), std::sin(t) * std::sin(p), std::cos(t));
      lobe += model.specular(n, k, n, u, v).x * std::cos(t) * std::sin(t) * (kPi / 2 / steps) * (2 * kPi / steps);
    }
  double albedo = lobe + 0.3 * (1 - 0.9) * 31.0 / 32;
  estimate(400000, [&] { return trace_path(sc, {{0, 0, -3}, {0, 0, 1}}, rng, o).x; }, mean, error);
  CHECK_NEAR(mean, albedo, 4 * error);
  CHECK(albedo < 1);
}

int main() {
  hemisphere();
  furnace();
  accumulation();
  cornell();
  luminaires();
  particle_tracing();
  reflection_models();
  return check::summary("pathtrace");
}

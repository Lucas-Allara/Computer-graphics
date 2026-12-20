#include "cg/pathtrace.h"

#include <algorithm>
#include <omp.h>

#include "cg/brdf.h"

namespace cg {

Vec3 sample_hemisphere(Vec3 n, double u1, double u2, HemisphereSampling s) {
  double z = s == HemisphereSampling::Uniform ? u1 : std::sqrt(u1);
  double r = std::sqrt(std::max(0.0, 1 - z * z)), phi = 2 * kPi * u2;
  Vec3 t, b;
  orthonormal_basis(n, t, b);
  return t * (r * std::cos(phi)) + b * (r * std::sin(phi)) + n * z;
}

double hemisphere_pdf(Vec3 n, Vec3 d, HemisphereSampling s) {
  double c = dot(n, d);
  if (c <= 0) return 0;
  return s == HemisphereSampling::Uniform ? 1 / (2 * kPi) : c / kPi;
}

bool sample_sphere_cone(Vec3 x, Vec3 center, double radius, double u1, double u2, Vec3& direction, double& pdf) {
  Vec3 to = center - x;
  double d2 = dot(to, to);
  if (d2 <= radius * radius) return false;
  double cos_max = std::sqrt(1 - radius * radius / d2);
  double cos_a = 1 - u1 + u1 * cos_max, sin_a = std::sqrt(std::max(0.0, 1 - cos_a * cos_a)), phi = 2 * kPi * u2;
  Vec3 w = to / std::sqrt(d2), u, v;
  orthonormal_basis(w, u, v);
  direction = u * (std::cos(phi) * sin_a) + v * (std::sin(phi) * sin_a) + w * cos_a;
  pdf = 1 / (2 * kPi * (1 - cos_max));
  return true;
}

double emission_pattern(double exponent, double cos_theta) {
  if (cos_theta <= 0) return 0;
  return exponent == 1 ? 1 : (exponent + 1) / 2 * std::pow(cos_theta, exponent - 1);
}

namespace {

double schlick(double cosine, double n1, double n2) {
  double r0 = (n1 - n2) / (n1 + n2);
  r0 *= r0;
  return r0 + (1 - r0) * std::pow(1 - cosine, 5);
}

// Light arriving at p with normal n directly from the emissive quads and spheres, times the BRDF.
// brdf(l) gives pi times the BRDF for the direction l towards the light, which is the diffuse
// color itself for Lambert.
template <class F>
Vec3 direct_light(const Scene& scene, Vec3 p, Vec3 n, F&& brdf, Rng& rng, const PathOptions& o) {
  Vec3 sum;
  for (const Quad& q : scene.quads) {
    const RtMaterial& lm = scene.materials[q.material];
    if (max_component(lm.emission) <= 0) continue;
    Vec3 cr = cross(q.edge_u, q.edge_v);
    double area = length(cr);
    Vec3 ln = cr / area;
    Vec3 y = q.corner + q.edge_u * rng.uniform() + q.edge_v * rng.uniform();
    Vec3 to = y - p;
    double d2 = dot(to, to), d = std::sqrt(d2);
    Vec3 l = to / d;
    double cos_x = dot(n, l), cos_y = -dot(ln, l);
    if (cos_x <= 0 || cos_y <= 0) continue;  // behind the surface or behind the light
    if (scene.occluded({p + n * o.epsilon, l}, 0, d - 2 * o.epsilon)) continue;
    // Uniform point on the light, pdf 1 / area in area measure, converted to solid angle by
    // cos_y / d^2.
    Vec3 le = lm.emission_exponent == 1 ? lm.emission : lm.emission * emission_pattern(lm.emission_exponent, cos_y);
    sum += le * brdf(l) * (cos_x * cos_y * area / (kPi * d2));
  }
  for (const Sphere& sp : scene.spheres) {
    const RtMaterial& lm = scene.materials[sp.material];
    if (max_component(lm.emission) <= 0) continue;
    Vec3 l;
    double pdf, dist, cos_y;
    if (o.sphere_cone) {
      if (!sample_sphere_cone(p, sp.center, sp.radius, rng.uniform(), rng.uniform(), l, pdf)) continue;
      if (!intersect_sphere({p, l}, sp.center, sp.radius, 0, kInfinity, dist)) continue;  // grazing, by rounding
      cos_y = -dot((p + l * dist - sp.center) / sp.radius, l);
    } else {
      // A uniform point on the whole sphere, density 1 / (4 pi R^2) in area. Only the points that
      // face x, cos_y > 0, can be seen from it.
      double z = 2 * rng.uniform() - 1, phi = 2 * kPi * rng.uniform(), r = std::sqrt(std::max(0.0, 1 - z * z));
      Vec3 ln(r * std::cos(phi), r * std::sin(phi), z);
      Vec3 to = sp.center + ln * sp.radius - p;
      double d2 = dot(to, to);
      dist = std::sqrt(d2), l = to / dist, cos_y = -dot(ln, l);
      if (cos_y <= 0) continue;
      pdf = d2 / (cos_y * 4 * kPi * sp.radius * sp.radius);
    }
    double cos_x = dot(n, l);
    if (cos_x <= 0) continue;
    // Visible when the first thing the shadow ray meets is this sphere. Stopping the ray a little
    // before the point fails here, because moving the origin off the surface shortens the way to
    // an oblique point of the sphere by more than the offset.
    SurfaceHit g;
    if (!scene.intersect({p + n * o.epsilon, l}, 0, kInfinity, g) ||
        std::fabs(length(g.point - sp.center) - sp.radius) > 1e-6 * (1 + sp.radius))
      continue;
    sum += lm.emission * emission_pattern(lm.emission_exponent, cos_y) * brdf(l) * (cos_x / (kPi * pdf));
  }
  return sum;
}

// Tangent of the Ashikhmin-Shirley frame, around the y axis, or around x where n is along y.
Vec3 brush_tangent(Vec3 n) {
  Vec3 t = cross(Vec3(0, 1, 0), n);
  if (dot(t, t) < 1e-12) t = cross(Vec3(1, 0, 0), n);
  return normalize(t);
}

}  // namespace

Vec3 trace_path(const Scene& scene, Ray ray, Rng& rng, const PathOptions& o) {
  Vec3 weight(1.0), radiance(0.0);
  bool count_emission = true;
  for (int bounce = 0;; ++bounce) {
    SurfaceHit h;
    if (!scene.intersect(ray, 0, kInfinity, h)) {
      radiance += weight * scene.sky(ray.direction);
      break;
    }
    const RtMaterial& m = scene.materials[h.material];
    if (max_component(m.emission) > 0) {
      // Lights are one-sided and end the path.
      if (count_emission && h.front_face)
        radiance += weight * (m.emission_exponent == 1 ? m.emission
                                                       : m.emission * emission_pattern(m.emission_exponent, -dot(h.normal, ray.direction)));
      break;
    }
    if (bounce == o.max_bounces) break;
    Vec3 n = h.normal, kd = scene.material_color(m, h.point);
    double choice = rng.uniform();
    if (choice < m.mirror) {
      // Specular reflection, chosen with probability km, which cancels the factor km of the BRDF.
      ray = {h.point + n * o.epsilon, reflect(ray.direction, n)};
      count_emission = true;
      continue;
    }
    if (choice < m.mirror + m.transparency) {
      double n1 = h.front_face ? 1.0 : m.ior, n2 = h.front_face ? m.ior : 1.0;
      Vec3 t;
      bool can_refract = refract(ray.direction, n, n1 / n2, t);
      double cos = n1 > n2 && can_refract ? -dot(t, n) : -dot(ray.direction, n);
      if (!can_refract || rng.uniform() < schlick(cos, n1, n2))
        ray = {h.point + n * o.epsilon, reflect(ray.direction, n)};
      else
        ray = {h.point - n * o.epsilon, t};
      count_emission = true;
      continue;
    }
    if (m.brdf == RtMaterial::Brdf::Coupled) {
      CoupledBrdf c{m.r0, kd};
      double cos_o = -dot(n, ray.direction), rf = c.specular(cos_o);
      if (rng.uniform() < rf) {
        ray = {h.point + n * o.epsilon, reflect(ray.direction, n)};
        count_emission = true;
        continue;
      }
      // The matte branch, taken with probability 1 - Rf(theta_o), which divides its estimates.
      if (o.next_event)
        radiance += weight * direct_light(scene, h.point, n, [&](Vec3 l) { return c.matte(dot(n, l), cos_o) * (kPi / (1 - rf)); }, rng, o);
      Vec3 d = sample_hemisphere(n, rng.uniform(), rng.uniform(), HemisphereSampling::Cosine);
      weight *= c.matte(dot(n, d), cos_o) * (kPi / (1 - rf));  // f cos / (pdf (1 - Rf)) with pdf = cos / pi
      ray = {h.point + n * o.epsilon, d};
      count_emission = !o.next_event;
      continue;
    }
    if (m.brdf == RtMaterial::Brdf::AshikhminShirley) {
      AshikhminShirley as{kd, m.rs, m.nu, m.nv};
      Vec3 u = brush_tangent(n), v = cross(n, u), wo = -ray.direction;
      if (o.next_event)
        radiance += weight * direct_light(scene, h.point, n, [&](Vec3 l) { return as(l, wo, n, u, v) * kPi; }, rng, o);
      double p_lobe = max_component(kd) <= 0 ? 1 : 0.5;
      double u1 = rng.uniform(), u2 = rng.uniform();
      Vec3 d;
      if (rng.uniform() < p_lobe) {
        Vec3 hv = as.sample_half(u1, u2, n, u, v);
        d = hv * (2 * dot(wo, hv)) - wo;
      } else {
        d = sample_hemisphere(n, u1, u2, HemisphereSampling::Cosine);
      }
      double c = dot(n, d);
      if (c <= 0) break;
      double pdf = p_lobe * as.specular_pdf(wo, d, n, u, v) + (1 - p_lobe) * c / kPi;
      weight *= as(d, wo, n, u, v) * (c / pdf);
      ray = {h.point + n * o.epsilon, d};
      count_emission = !o.next_event;
      continue;
    }
    // Diffuse bounce. The probability of this branch, 1 - km - kt, cancels the same factor of the
    // diffuse part of the BRDF.
    if (o.next_event) radiance += weight * direct_light(scene, h.point, n, [&](Vec3) { return kd; }, rng, o);
    Vec3 d = sample_hemisphere(n, rng.uniform(), rng.uniform(), o.sampling);
    double pdf = hemisphere_pdf(n, d, o.sampling);
    if (pdf <= 0) break;
    weight *= kd * (dot(n, d) / (kPi * pdf));  // f_r cos / pdf with f_r = kd / pi
    ray = {h.point + n * o.epsilon, d};
    count_emission = !o.next_event;
  }
  return radiance;
}

Vec3 accumulate(Vec3 mean, Vec3 sample, int previous_count) {
  return mean + (sample - mean) / double(previous_count + 1);
}

Image render_path(const Scene& scene, const RayCamera& cam, int width, int height, int spp, const PathOptions& o,
                  uint64_t seed, const std::function<void(int, const Image&)>& progress) {
  Image mean(width, height);
  for (int s = 0; s < spp; ++s) {
#pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        Rng rng(seed * 0x2545F4914F6CDD1Dull ^ (uint64_t(s) << 40) ^ (uint64_t(y) << 20) ^ uint64_t(x));
        rng.next_u64();
        Ray r = cam.generate(x + rng.uniform(), y + rng.uniform(), width, height);
        mean.at(x, y) = accumulate(mean.at(x, y), trace_path(scene, r, rng, o), s);
      }
    if (progress) progress(s + 1, mean);
  }
  return mean;
}

// --------------------------------------------------------------------------- particle tracing

ParticleTracer::ParticleTracer(const Scene& scene, double texels_per_unit) : scene_(scene) {
  for (const Quad& q : scene.quads) {
    Texture t;
    t.nu = std::max(1, int(std::lround(length(q.edge_u) * texels_per_unit)));
    t.nv = std::max(1, int(std::lround(length(q.edge_v) * texels_per_unit)));
    t.sum.assign(size_t(t.nu) * size_t(t.nv), Vec3(0.0));
    textures_.push_back(t);
  }
}

// The closest quad along the ray, with its coordinates (s, u) in [0, 1]^2, if nothing else of the
// scene is in front of it.
bool ParticleTracer::first_quad(const Ray& r, int& q, double& t, double& s, double& u) const {
  q = -1;
  t = kInfinity;
  for (int i = 0; i < int(scene_.quads.size()); ++i) {
    const Quad& qd = scene_.quads[size_t(i)];
    Vec3 n = cross(qd.edge_u, qd.edge_v);
    double tt;
    if (!intersect_plane(r, qd.corner, n, 0, t, tt)) continue;
    Vec3 d = r.at(tt) - qd.corner, w = n / dot(n, n);
    double ss = dot(w, cross(d, qd.edge_v)), uu = dot(w, cross(qd.edge_u, d));
    if (ss < 0 || ss > 1 || uu < 0 || uu > 1) continue;
    q = i, t = tt, s = ss, u = uu;
  }
  if (q < 0) return false;
  SurfaceHit h;
  return !(scene_.intersect(r, 0, t * (1 - 1e-9), h));
}

void ParticleTracer::trace(long particles, uint64_t seed, bool indirect_only) {
  // Lights chosen with probability proportional to their power pi emission area, summed over the
  // channels, and each particle carrying the power of its light divided by that probability.
  std::vector<int> lights;
  std::vector<double> cdf;
  double total = 0;
  for (int i = 0; i < int(scene_.quads.size()); ++i) {
    const Quad& q = scene_.quads[size_t(i)];
    const RtMaterial& m = scene_.materials[size_t(q.material)];
    if (max_component(m.emission) <= 0) continue;
    total += kPi * length(cross(q.edge_u, q.edge_v)) * (m.emission.x + m.emission.y + m.emission.z);
    lights.push_back(i), cdf.push_back(total);
  }
  if (lights.empty() || particles <= 0) return;
  const double eps = 1e-6;
  int threads = omp_get_max_threads();
  std::vector<std::vector<std::vector<Vec3>>> local(static_cast<size_t>(threads));
#pragma omp parallel
  {
    auto& mine = local[size_t(omp_get_thread_num())];
    mine.resize(textures_.size());
    for (size_t i = 0; i < textures_.size(); ++i) mine[i].assign(textures_[i].sum.size(), Vec3(0.0));
#pragma omp for schedule(dynamic, 4096)
    for (long k = 0; k < particles; ++k) {
      Rng rng(seed * 0x9E3779B97F4A7C15ull ^ uint64_t(k) * 0xD1B54A32D192ED03ull);
      rng.next_u64();
      size_t li = size_t(std::lower_bound(cdf.begin(), cdf.end(), rng.uniform() * total) - cdf.begin());
      li = std::min(li, lights.size() - 1);
      const Quad& lq = scene_.quads[size_t(lights[li])];
      const RtMaterial& lm = scene_.materials[size_t(lq.material)];
      double prob = (cdf[li] - (li > 0 ? cdf[li - 1] : 0)) / total;
      Vec3 ln = cross(lq.edge_u, lq.edge_v);
      double area = length(ln);
      ln = ln / area;
      Vec3 phi = lm.emission * (kPi * area / prob);
      // Direction with density proportional to cos^e, the height over the light being u^(1/(e+1)).
      double z = std::pow(rng.uniform(), 1 / (lm.emission_exponent + 1)), a = 2 * kPi * rng.uniform();
      double r = std::sqrt(std::max(0.0, 1 - z * z));
      Vec3 tu, tv;
      orthonormal_basis(ln, tu, tv);
      Vec3 dir = tu * (r * std::cos(a)) + tv * (r * std::sin(a)) + ln * z;
      Vec3 origin = lq.corner + lq.edge_u * rng.uniform() + lq.edge_v * rng.uniform() + ln * eps;
      for (bool first = true;; first = false) {
        int q;
        double t, s, u;
        if (!first_quad({origin, dir}, q, t, s, u)) break;
        const Quad& hq = scene_.quads[size_t(q)];
        Vec3 c = origin + dir * t, n = normalize(cross(hq.edge_u, hq.edge_v));
        if (dot(n, dir) > 0) n = -n;  // facing the particle
        Vec3 refl = scene_.material_color(scene_.materials[size_t(hq.material)], c);
        if (!(first && indirect_only)) {
          const Texture& tx = textures_[size_t(q)];
          int i = std::min(tx.nu - 1, int(s * tx.nu)), j = std::min(tx.nv - 1, int(u * tx.nv));
          double texel_area = length(cross(hq.edge_u, hq.edge_v)) / (tx.nu * tx.nv);
          mine[size_t(q)][size_t(j) * size_t(tx.nu) + size_t(i)] += refl * phi / (kPi * texel_area);
        }
        if (rng.uniform() >= 0.5) break;
        phi = refl * phi * 2.0;
        origin = c + n * eps;
        dir = sample_hemisphere(n, rng.uniform(), rng.uniform(), HemisphereSampling::Cosine);
      }
    }
  }
  for (const auto& mine : local)
    for (size_t q = 0; q < textures_.size() && q < mine.size(); ++q)
      for (size_t i = 0; i < mine[q].size(); ++i) textures_[q].sum[i] += mine[q][i];
  particles_ += particles;
}

Vec3 ParticleTracer::radiance(int q, Vec3 p) const {
  const Quad& qd = scene_.quads[size_t(q)];
  const RtMaterial& m = scene_.materials[size_t(qd.material)];
  Vec3 n = cross(qd.edge_u, qd.edge_v), d = p - qd.corner, w = n / dot(n, n);
  double s = dot(w, cross(d, qd.edge_v)), u = dot(w, cross(qd.edge_u, d));
  const Texture& tx = textures_[size_t(q)];
  int i = std::clamp(int(s * tx.nu), 0, tx.nu - 1), j = std::clamp(int(u * tx.nv), 0, tx.nv - 1);
  Vec3 stored = particles_ > 0 ? tx.sum[size_t(j) * size_t(tx.nu) + size_t(i)] / double(particles_) : Vec3(0.0);
  return stored + m.emission;
}

Image ParticleTracer::render(const RayCamera& cam, int width, int height, int samples, bool direct, uint64_t seed) const {
  Image img(width, height);
  PathOptions o;
#pragma omp parallel for schedule(dynamic)
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      Rng rng(seed * 0x2545F4914F6CDD1Dull ^ (uint64_t(y) << 20) ^ uint64_t(x));
      rng.next_u64();
      Vec3 sum;
      for (int k = 0; k < samples; ++k) {
        Ray r = cam.generate(x + rng.uniform(), y + rng.uniform(), width, height);
        int q;
        double t, s, u;
        if (!first_quad(r, q, t, s, u)) continue;
        const Quad& qd = scene_.quads[size_t(q)];
        const RtMaterial& m = scene_.materials[size_t(qd.material)];
        Vec3 p = r.at(t), n = normalize(cross(qd.edge_u, qd.edge_v));
        if (dot(n, r.direction) > 0) n = -n;
        if (max_component(m.emission) > 0) {
          sum += m.emission * emission_pattern(m.emission_exponent, -dot(normalize(cross(qd.edge_u, qd.edge_v)), r.direction));
          continue;
        }
        sum += radiance(q, p) - m.emission;
        if (direct) {
          Vec3 kd = scene_.material_color(m, p);
          sum += direct_light(scene_, p, n, [&](Vec3) { return kd; }, rng, o);
        }
      }
      img.at(x, y) = sum / double(samples);
    }
  return img;
}

Image tonemap(const Image& radiance, double exposure, double gamma) {
  Image out = radiance;
#pragma omp parallel for schedule(static)
  for (long i = 0; i < long(out.pixels.size()); ++i)
    for (int c = 0; c < 3; ++c) {
      double& v = out.pixels[size_t(i)][c];
      v = std::pow(1 - std::exp(-std::max(0.0, v) * exposure), 1 / gamma);
    }
  return out;
}

}  // namespace cg

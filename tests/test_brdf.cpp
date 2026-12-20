// Reflection models of FCG chapter 24, Schlick's term, the coupled model and Ashikhmin-Shirley.
#include <cmath>

#include "cg/brdf.h"
#include "cg/raytrace.h"
#include "check.h"

using namespace cg;

// Integral over the hemisphere around z of f(k) cos(theta) dw, by the midpoint rule in theta and phi.
template <class F>
static double hemisphere_integral(F f, int n = 600) {
  double sum = 0, dt = kPi / 2 / n, dp = 2 * kPi / n;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double t = (i + 0.5) * dt, p = (j + 0.5) * dp;
      Vec3 k(std::sin(t) * std::cos(p), std::sin(t) * std::sin(p), std::cos(t));
      sum += f(k) * std::cos(t) * std::sin(t) * dt * dp;
    }
  return sum;
}

static Vec3 random_unit_up(Rng& rng) {
  double z = rng.uniform(), phi = 2 * kPi * rng.uniform(), r = std::sqrt(1 - z * z);
  return {r * std::cos(phi), r * std::sin(phi), z};
}

static void fresnel() {
  CHECK_NEAR(schlick(1.0, 0.04), 0.04, 1e-15);
  CHECK_NEAR(schlick(0.0, 0.04), 1.0, 1e-15);
  CHECK(schlick(0.5, 0.04) > 0.04 && schlick(0.2, 0.04) > schlick(0.5, 0.04));
  // The indices of FCG 24.3, water, glass and diamond.
  CHECK_NEAR(normal_reflectance(1.33), 0.0200593, 1e-7);
  CHECK_NEAR(normal_reflectance(1.5), 0.04, 1e-15);
  CHECK_NEAR(normal_reflectance(2.4), 0.1695502, 1e-7);
  CHECK_CLOSE(schlick(0.3, Vec3(0.9, 0.6, 0.2)), Vec3(schlick(0.3, 0.9), schlick(0.3, 0.6), schlick(0.3, 0.2)), 1e-15);
}

static void coupled() {
  // With Rm = 1 the polish and the matte term reflect exactly what arrives, at every angle.
  CoupledBrdf c;
  c.r0 = 0.05, c.rm = Vec3(1.0);
  double worst = 0;
  for (double theta : {0.0, 0.6, 1.1, 1.4, 1.55}) {
    double ci = std::cos(theta);
    double total = c.specular(ci) + hemisphere_integral([&](Vec3 k) { return c.matte(ci, k.z).x; });
    worst = std::max(worst, std::fabs(total - 1));
  }
  CHECK(worst < 1e-5);
  // The matte term with the k of eq. 24.2 and the factors of eq. 24.3, as printed, reflects
  // R0 + 1 / (1 - R0) at normal incidence, about 10 % more than arrives.
  double k = 21 / (20 * kPi * (1 - c.r0));
  double printed = c.specular(1) + hemisphere_integral([&](Vec3 d) { return k * (1 - std::pow(1 - 1.0, 5)) * (1 - std::pow(1 - d.z, 5)); });
  CHECK_NEAR(printed, c.r0 + 1 / (1 - c.r0), 1e-5);
  CHECK(printed > 1.1);
  // Reciprocal, and the matte share falls towards grazing angles while the mirror share grows.
  CHECK_NEAR(c.matte(0.3, 0.8).x, c.matte(0.8, 0.3).x, 1e-15);
  CHECK(c.matte(1, 1).x > c.matte(0.1, 1).x && c.specular(0.1) > c.specular(1));
}

static void ashikhmin_shirley() {
  Vec3 n(0, 0, 1), u(1, 0, 0), v(0, 1, 0);
  // The constant 28 / (23 pi) of eq. 24.7 makes the diffuse albedo Rd (1 - Rs) [1 - (1 - cos / 2)^5].
  AshikhminShirley a;
  a.rd = Vec3(0.8), a.rs = Vec3(0.1);
  double worst = 0;
  for (double theta : {0.0, 0.7, 1.3}) {
    Vec3 k1(std::sin(theta), 0, std::cos(theta));
    double albedo = hemisphere_integral([&](Vec3 k) { return a.diffuse(k1, k, n).x; });
    worst = std::max(worst, std::fabs(albedo - 0.8 * 0.9 * (1 - std::pow(1 - std::cos(theta) / 2, 5))));
  }
  CHECK(worst < 1e-5);

  // Reciprocity of both terms, with an anisotropic lobe in a tilted frame.
  Rng rng(9);
  a.nu = 20, a.nv = 300;
  Vec3 tn = normalize(Vec3(0.2, -0.3, 1)), tu = normalize(cross(Vec3(0, 1, 0), tn)), tv = cross(tn, tu);
  double asym = 0;
  for (int i = 0; i < 1000; ++i) {
    Vec3 k1 = random_unit_up(rng), k2 = random_unit_up(rng);
    k1 = tu * k1.x + tv * k1.y + tn * k1.z, k2 = tu * k2.x + tv * k2.y + tn * k2.z;
    Vec3 f12 = a(k1, k2, tn, tu, tv), f21 = a(k2, k1, tn, tu, tv);
    asym = std::max(asym, check::dist(f12, f21) / std::max(1e-12, length(f12)));
  }
  CHECK(asym < 1e-12);

  // The half vectors of eqs. 24.13 and 24.14 have the density of eq. 24.10. The density integrates
  // to one, and the sample means of n.h, (h.u)^2 and (h.v)^2 agree with their integrals.
  for (auto [nu, nv] : {std::pair<double, double>{10, 1000}, {50, 50}, {3, 200}}) {
    AshikhminShirley b;
    b.nu = nu, b.nv = nv;
    CHECK_NEAR(hemisphere_integral([&](Vec3 h) { return b.half_pdf(h, n, u, v) / h.z; }, 1500), 1, 1e-4);
    const int samples = 400000;
    double m[3] = {};
    for (int i = 0; i < samples; ++i) {
      Vec3 h = b.sample_half(rng.uniform(), rng.uniform(), n, u, v);
      m[0] += h.z / samples, m[1] += h.x * h.x / samples, m[2] += h.y * h.y / samples;
    }
    double q[3] = {hemisphere_integral([&](Vec3 h) { return b.half_pdf(h, n, u, v); }, 1500),
                   hemisphere_integral([&](Vec3 h) { return b.half_pdf(h, n, u, v) * h.x * h.x / h.z; }, 1500),
                   hemisphere_integral([&](Vec3 h) { return b.half_pdf(h, n, u, v) * h.y * h.y / h.z; }, 1500)};
    CHECK_NEAR(m[0], q[0], 1e-3);
    CHECK_NEAR(m[1], q[1], 2e-3);
    CHECK_NEAR(m[2], q[2], 2e-3);
  }

  // Plausible, the albedo stays below one, here with the lobe sampled as the path tracer does.
  double most = 0;
  for (auto [nu, nv, rs, rd] : {std::tuple<double, double, double, double>{10, 10, 1, 0}, {100, 100, 1, 0},
                                {10, 1000, 1, 0}, {400, 400, 0.05, 1}, {10, 10, 0.05, 1}})
    for (double theta : {0.0, 0.8, 1.4}) {
      AshikhminShirley b;
      b.nu = nu, b.nv = nv, b.rs = Vec3(rs), b.rd = Vec3(rd);
      Vec3 k1(0.6 * std::sin(theta), 0.8 * std::sin(theta), std::cos(theta));
      double spec = 0;
      const int samples = 100000;
      for (int i = 0; i < samples; ++i) {
        Vec3 h = b.sample_half(rng.uniform(), rng.uniform(), n, u, v), k2 = h * (2 * dot(k1, h)) - k1;
        if (k2.z > 0) spec += b.specular(k1, k2, n, u, v).x * k2.z / b.specular_pdf(k1, k2, n, u, v) / samples;
      }
      most = std::max(most, spec + hemisphere_integral([&](Vec3 k) { return b.diffuse(k1, k, n).x; }, 300));
    }
  CHECK(most < 0.98);
}

int main() {
  fresnel();
  coupled();
  ashikhmin_shirley();
  return check::summary("brdf");
}

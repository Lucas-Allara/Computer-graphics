#include "cg/brdf.h"

#include <algorithm>
#include <cmath>

namespace cg {

namespace {

double pow5(double x) { return x * x * x * x * x; }

}  // namespace

double schlick(double cos_theta, double r0) { return r0 + (1 - r0) * pow5(1 - cos_theta); }

Vec3 schlick(double cos_theta, Vec3 r0) { return r0 + (Vec3(1.0) - r0) * pow5(1 - cos_theta); }

double normal_reflectance(double ior) { return (ior - 1) * (ior - 1) / ((ior + 1) * (ior + 1)); }

Vec3 CoupledBrdf::matte(double cos_i, double cos_o) const {
  if (cos_i <= 0 || cos_o <= 0) return Vec3(0.0);
  double k = 21 / (20 * kPi * (1 - r0));
  return rm * (k * (1 - specular(cos_i)) * (1 - specular(cos_o)));
}

double AshikhminShirley::lobe(Vec3 h, Vec3 n, Vec3 u, Vec3 v) const {
  double nh = dot(n, h), hu = dot(h, u), hv = dot(h, v), s2 = 1 - nh * nh;
  if (nh <= 0) return 0;
  if (s2 < 1e-14) return 1;  // h = n, where (n.h)^e = 1 whatever the exponent
  return std::pow(nh, (nu * hu * hu + nv * hv * hv) / s2);
}

Vec3 AshikhminShirley::specular(Vec3 k1, Vec3 k2, Vec3 n, Vec3 u, Vec3 v) const {
  double c1 = dot(n, k1), c2 = dot(n, k2);
  if (c1 <= 0 || c2 <= 0) return Vec3(0.0);
  Vec3 h = normalize(k1 + k2);
  double kh = dot(k1, h);
  double c = std::sqrt((nu + 1) * (nv + 1)) / (8 * kPi) * lobe(h, n, u, v) / (kh * std::max(c1, c2));
  return schlick(kh, rs) * c;
}

Vec3 AshikhminShirley::diffuse(Vec3 k1, Vec3 k2, Vec3 n) const {
  double c1 = dot(n, k1), c2 = dot(n, k2);
  if (c1 <= 0 || c2 <= 0) return Vec3(0.0);
  double f = (1 - pow5(1 - c1 / 2)) * (1 - pow5(1 - c2 / 2));
  return rd * (Vec3(1.0) - rs) * (28 / (23 * kPi) * f);
}

Vec3 AshikhminShirley::sample_half(double xi1, double xi2, Vec3 n, Vec3 u, Vec3 v) const {
  // The quadrant from xi1 and phi inside it by eq. 24.13, mirrored into the other three, which
  // keeps the density and stratifies the four quadrants.
  int q = std::min(3, int(4 * xi1));
  double t = 4 * xi1 - q;
  double phi = std::atan(std::sqrt((nu + 1) / (nv + 1)) * std::tan(kPi * t / 2));
  if (q == 1) phi = kPi - phi;
  if (q == 2) phi = kPi + phi;
  if (q == 3) phi = 2 * kPi - phi;
  double c = std::cos(phi), s = std::sin(phi);
  double cos_theta = std::pow(1 - xi2, 1 / (nu * c * c + nv * s * s + 1));
  double sin_theta = std::sqrt(std::max(0.0, 1 - cos_theta * cos_theta));
  return u * (sin_theta * c) + v * (sin_theta * s) + n * cos_theta;
}

double AshikhminShirley::half_pdf(Vec3 h, Vec3 n, Vec3 u, Vec3 v) const {
  return std::sqrt((nu + 1) * (nv + 1)) / (2 * kPi) * lobe(h, n, u, v);
}

double AshikhminShirley::specular_pdf(Vec3 k1, Vec3 k2, Vec3 n, Vec3 u, Vec3 v) const {
  Vec3 h = normalize(k1 + k2);
  double kh = dot(k1, h);
  if (kh <= 0) return 0;
  return half_pdf(h, n, u, v) / (4 * kh);
}

}  // namespace cg

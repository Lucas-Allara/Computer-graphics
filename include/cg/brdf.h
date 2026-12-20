// Reflection models of FCG chapter 24, Schlick's Fresnel term, the coupled model of a smooth
// polish over a matte substrate and the anisotropic Phong model of Ashikhmin and Shirley, with the
// sampling of its lobe. Directions point away from the surface, and all of them are unit vectors.
#pragma once

#include "cg/math.h"

namespace cg {

// Schlick's approximation of the Fresnel equations (FCG 24.3), R(theta) = R0 + (1 - R0)(1 - cos
// theta)^5, with R0 the reflectance at normal incidence, set by eye or from data for a metal.
double schlick(double cos_theta, double r0);
Vec3 schlick(double cos_theta, Vec3 r0);
// R0 of a dielectric in air, ((n - 1) / (n + 1))^2, 0.02 for water and 0.17 for diamond.
double normal_reflectance(double ior);

// Coupled model (FCG 24.4, Shirley, Smits, Hu and Lafortune 1997). The polish reflects as a mirror
// with the weight Rf(theta) of Schlick, and the light it lets through comes back from the substrate
// as the matte term k Rm [1 - Rf(theta)] [1 - Rf(theta')], which is reciprocal and fades towards
// grazing angles. k = 21 / (20 pi (1 - R0)) makes the reflected energy exactly one for Rm = 1. The
// book writes the matte term in eq. 24.3 as k Rm [1 - (1 - cos theta)^5] [1 - (1 - cos theta')^5]
// with the same k, which drops the factor (1 - R0)^2 and reflects more than arrives.
struct CoupledBrdf {
  double r0 = 0.05;  // of the polish, between about 0.03 and 0.06 for common indices
  Vec3 rm{0.5};      // reflectance of the substrate
  double specular(double cos_theta) const { return schlick(cos_theta, r0); }
  Vec3 matte(double cos_i, double cos_o) const;
};

// Anisotropic Phong model of Ashikhmin and Shirley (FCG 24.5), with the frame (u, v, n) of the
// surface. The specular lobe of eq. 24.9,
//   sqrt((nu + 1)(nv + 1)) / (8 pi) (n.h)^((nu (h.u)^2 + nv (h.v)^2) / (1 - (n.h)^2))
//     / ((h.k) max(cos theta_i, cos theta_o)) F(k.h),
// with h the half vector and F Schlick's term with Rs, is a highlight stretched along u when
// nu < nv. The diffuse term of eq. 24.7,
//   28 Rd / (23 pi) (1 - Rs) [1 - (1 - cos theta_i / 2)^5] [1 - (1 - cos theta_o / 2)^5],
// takes away what the lobe reflects, so the color of the substrate fades at grazing angles.
struct AshikhminShirley {
  Vec3 rd{0.5}, rs{0.05};
  double nu = 100, nv = 100;
  Vec3 specular(Vec3 k1, Vec3 k2, Vec3 n, Vec3 u, Vec3 v) const;
  Vec3 diffuse(Vec3 k1, Vec3 k2, Vec3 n) const;
  Vec3 operator()(Vec3 k1, Vec3 k2, Vec3 n, Vec3 u, Vec3 v) const { return specular(k1, k2, n, u, v) + diffuse(k1, k2, n); }
  // Half vector with the density of eq. 24.10, ph(h) = sqrt((nu + 1)(nv + 1)) / (2 pi) (n.h)^e,
  // by eqs. 24.13 and 24.14 in the first quadrant, tan(phi) = sqrt((nu + 1)/(nv + 1)) tan(pi xi / 2)
  // and cos(theta) = (1 - xi2)^(1 / (nu cos^2 phi + nv sin^2 phi + 1)), with xi1 spread over the
  // four quadrants.
  Vec3 sample_half(double xi1, double xi2, Vec3 n, Vec3 u, Vec3 v) const;
  double half_pdf(Vec3 h, Vec3 n, Vec3 u, Vec3 v) const;
  // Density of k2 = 2 (k1.h) h - k1 with h from sample_half, ph(h) / (4 k1.h) (eq. 24.12).
  double specular_pdf(Vec3 k1, Vec3 k2, Vec3 n, Vec3 u, Vec3 v) const;

 private:
  double lobe(Vec3 h, Vec3 n, Vec3 u, Vec3 v) const;  // (n.h)^e of the lobe
};

}  // namespace cg

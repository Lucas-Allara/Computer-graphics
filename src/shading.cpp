#include "cg/shading.h"

#include <limits>

namespace cg {

LightSample sample_light(const Light& light, Vec3 p) {
  if (light.type == LightType::Directional)
    return {normalize(light.direction), light.intensity, std::numeric_limits<double>::infinity()};
  Vec3 to = light.position - p;
  double d = length(to);
  Vec3 l = to / d;
  Vec3 intensity = light.intensity;
  if (light.attenuate) intensity = intensity / (d * d);
  if (light.type == LightType::Spot) {
    double c = dot(-l, normalize(light.direction));
    intensity = c < light.spot_cos_cutoff ? Vec3(0.0) : intensity * std::pow(c, light.spot_exponent);
  }
  return {l, intensity, d};
}

Vec3 phong_term(const Material& m, Vec3 n, Vec3 l, Vec3 v, Vec3 intensity, Specular model) {
  double cos_theta = dot(n, l);
  if (cos_theta <= 0) return Vec3(0.0);
  double cos_sigma = model == Specular::Phong ? dot(reflect(-l, n), v) : dot(n, normalize(l + v));
  double spec = std::pow(std::max(0.0, cos_sigma), m.shininess);
  return intensity * (m.kd * cos_theta + m.ks * spec);
}

Vec3 illuminate(const Material& m, Vec3 p, Vec3 n, Vec3 eye, const std::vector<Light>& lights,
                Vec3 ambient, Specular model) {
  Vec3 v = normalize(eye - p), c = ambient * m.ka;
  for (const Light& light : lights) {
    LightSample s = sample_light(light, p);
    c += phong_term(m, n, s.l, v, s.intensity, model);
  }
  return c;
}

Vec3 toon(const Material& m, Vec3 n, Vec3 l, Vec3 v, int bands) {
  double d = std::max(0.0, dot(n, l));
  double q = std::floor(d * bands + 0.5) / bands;
  double s = std::pow(std::max(0.0, dot(n, normalize(l + v))), m.shininess) > 0.5 ? 1.0 : 0.0;
  if (d <= 0) s = 0;
  return m.ka + m.kd * q + m.ks * s;
}

Vec3 gooch(Vec3 n, Vec3 l, Vec3 cool, Vec3 warm) {
  double kw = 0.5 * (1.0 + dot(n, l));
  return warm * kw + cool * (1 - kw);
}

Vec2 direction_to_equirect(Vec3 d) {
  d = normalize(d);
  double u = 0.5 + std::atan2(d.x, -d.z) / (2 * kPi);
  double v = std::acos(clamp(d.y, -1, 1)) / kPi;
  return {u, v};
}

Vec3 sample_equirect(const Image& env, Vec3 d) {
  Vec2 uv = direction_to_equirect(d);
  double x = uv.x * env.width - 0.5, y = uv.y * env.height - 0.5;
  int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  double fx = x - x0, fy = y - y0;
  auto at = [&](int xi, int yi) {
    xi = ((xi % env.width) + env.width) % env.width;  // wraps around in azimuth
    yi = std::min(std::max(yi, 0), env.height - 1);
    return env.at(xi, yi);
  };
  return lerp(lerp(at(x0, y0), at(x0 + 1, y0), fx), lerp(at(x0, y0 + 1), at(x0 + 1, y0 + 1), fx), fy);
}

Vec3 sky_color(Vec3 d, Vec3 sun) {
  d = normalize(d);
  if (d.y >= 0) {
    if (dot(d, normalize(sun)) > 0.995) return Vec3(6.0);  // the sun, brighter than white for the path tracer
    return lerp(Vec3(0.85, 0.9, 1.0), Vec3(0.25, 0.45, 0.85), std::pow(d.y, 0.5));
  }
  // Ground plane at y = -1 seen from the origin, with a checker of unit squares.
  double t = -1.0 / d.y;
  double gx = d.x * t, gz = d.z * t;
  bool odd = (int(std::floor(gx)) + int(std::floor(gz))) & 1;
  Vec3 g = odd ? Vec3(0.55, 0.5, 0.45) : Vec3(0.2, 0.18, 0.16);
  return lerp(g, Vec3(0.6, 0.65, 0.7), clamp(t / 40.0, 0, 1));  // fades into haze far away
}

Image sky_environment(int w, int h, Vec3 sun) {
  Image env(w, h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      double phi = (x + 0.5) / w * 2 * kPi - kPi, theta = (y + 0.5) / h * kPi;
      env.at(x, y) = sky_color({std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi)}, sun);
    }
  return env;
}

}  // namespace cg

#include "cg/texture.h"

#include <stdexcept>
#include <utility>

namespace cg {

namespace {

int wrap_index(int i, int n, Wrap wrap) {
  switch (wrap) {
    case Wrap::Repeat:
      return ((i % n) + n) % n;
    case Wrap::ClampToEdge:
      return std::min(std::max(i, 0), n - 1);
    case Wrap::MirroredRepeat: {
      int period = 2 * n;
      int k = ((i % period) + period) % period;
      return k < n ? k : period - 1 - k;
    }
  }
  return 0;
}

Image half_size(const Image& img) {
  Image out(std::max(1, img.width / 2), std::max(1, img.height / 2));
  for (int y = 0; y < out.height; ++y)
    for (int x = 0; x < out.width; ++x) {
      Vec3 s;
      for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i)
          s += img.at(std::min(2 * x + i, img.width - 1), std::min(2 * y + j, img.height - 1));
      out.at(x, y) = s * 0.25;
    }
  return out;
}

}  // namespace

Texture::Texture(const Image& base) {
  if (base.width <= 0 || base.height <= 0) throw std::invalid_argument("empty texture");
  mips_.push_back(base);
  while (mips_.back().width > 1 || mips_.back().height > 1) mips_.push_back(half_size(mips_.back()));
}

Vec3 Texture::texel(int level, int x, int y, Wrap wrap) const {
  const Image& m = mips_[level];
  return m.at(wrap_index(x, m.width, wrap), wrap_index(y, m.height, wrap));
}

Vec3 Texture::nearest(int level, Vec2 uv, Wrap wrap) const {
  const Image& m = mips_[level];
  return texel(level, int(std::floor(uv.x * m.width)), int(std::floor(uv.y * m.height)), wrap);
}

Vec3 Texture::bilinear(int level, Vec2 uv, Wrap wrap) const {
  const Image& m = mips_[level];
  double x = uv.x * m.width - 0.5, y = uv.y * m.height - 0.5;
  int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  double fx = x - x0, fy = y - y0;
  Vec3 top = lerp(texel(level, x0, y0, wrap), texel(level, x0 + 1, y0, wrap), fx);
  Vec3 bottom = lerp(texel(level, x0, y0 + 1, wrap), texel(level, x0 + 1, y0 + 1, wrap), fx);
  return lerp(top, bottom, fy);
}

Vec3 Texture::trilinear(double lod, Vec2 uv, Wrap wrap) const {
  lod = clamp(lod, 0, levels() - 1);
  int l0 = int(std::floor(lod));
  if (l0 >= levels() - 1) return bilinear(levels() - 1, uv, wrap);
  return lerp(bilinear(l0, uv, wrap), bilinear(l0 + 1, uv, wrap), lod - l0);
}

double Texture::lod(Vec2 dx, Vec2 dy) const {
  Vec2 size(width(), height());
  double lx = length(Vec2(dx.x * size.x, dx.y * size.y));
  double ly = length(Vec2(dy.x * size.x, dy.y * size.y));
  return std::log2(std::max({lx, ly, 1e-12}));
}

Vec3 Texture::sample(Vec2 uv, const Sampler& s) const {
  return s.filter == Filter::Nearest ? nearest(0, uv, s.wrap) : bilinear(0, uv, s.wrap);
}

Vec3 Texture::sample(Vec2 uv, Vec2 dx, Vec2 dy, const Sampler& s) const {
  switch (s.filter) {
    case Filter::Nearest:
      return nearest(0, uv, s.wrap);
    case Filter::Bilinear:
      return bilinear(0, uv, s.wrap);
    case Filter::Trilinear:
      return trilinear(lod(dx, dy), uv, s.wrap);
    case Filter::Anisotropic: {
      // The footprint is a parallelogram. Its long side is covered with several trilinear
      // lookups taken at the level of detail of its short side.
      Vec2 size(width(), height());
      double lx = length(Vec2(dx.x * size.x, dx.y * size.y));
      double ly = length(Vec2(dy.x * size.x, dy.y * size.y));
      double major = std::max(lx, ly), minor = std::max(std::min(lx, ly), 1e-12);
      int n = std::min(s.max_anisotropy, std::max(1, int(std::ceil(major / minor))));
      Vec2 axis = lx > ly ? dx : dy;
      double level = std::log2(std::max(major / n, 1e-12));
      Vec3 sum;
      for (int i = 0; i < n; ++i) sum += trilinear(level, uv + axis * ((i + 0.5) / n - 0.5), s.wrap);
      return sum / double(n);
    }
  }
  return Vec3(0.0);
}

Image checkerboard(int size, int squares, Vec3 a, Vec3 b) {
  Image img(size, size);
  for (int y = 0; y < size; ++y)
    for (int x = 0; x < size; ++x)
      img.at(x, y) = (((x * squares / size) + (y * squares / size)) % 2) ? b : a;
  return img;
}

Image uv_grid(int size, int cells) {
  Image img(size, size);
  int cell = size / cells;
  for (int y = 0; y < size; ++y)
    for (int x = 0; x < size; ++x) {
      double u = (x + 0.5) / size, v = (y + 0.5) / size;
      Vec3 c(0.25 + 0.7 * u, 0.3 + 0.4 * (1 - v), 0.95 - 0.7 * u);
      bool line = (x % cell) < std::max(1, size / 256) || (y % cell) < std::max(1, size / 256);
      bool odd = ((x / cell) + (y / cell)) % 2;
      img.at(x, y) = line ? Vec3(0.08) : (odd ? c * 0.8 : c);
    }
  return img;
}

Vec2 planar_uv(Vec3 p) { return {0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y)}; }

Vec2 spherical_uv(Vec3 p) {
  Vec3 d = normalize(p);
  return {0.5 + std::atan2(d.x, d.z) / (2 * kPi), std::acos(clamp(d.y, -1, 1)) / kPi};
}

Vec2 cylindrical_uv(Vec3 p) { return {0.5 + std::atan2(p.x, p.z) / (2 * kPi), 0.5 * (1.0 - p.y)}; }

// ---------------------------------------------------------------------------------- cubemaps

CubeCoord direction_to_cube(Vec3 d) {
  double ax = std::fabs(d.x), ay = std::fabs(d.y), az = std::fabs(d.z);
  int face;
  double sc, tc, ma;  // the names of the OpenGL specification
  if (ax >= ay && ax >= az) {
    face = d.x > 0 ? 0 : 1, ma = ax, sc = d.x > 0 ? -d.z : d.z, tc = -d.y;
  } else if (ay >= az) {
    face = d.y > 0 ? 2 : 3, ma = ay, sc = d.x, tc = d.y > 0 ? d.z : -d.z;
  } else {
    face = d.z > 0 ? 4 : 5, ma = az, sc = d.z > 0 ? d.x : -d.x, tc = -d.y;
  }
  return {face, {0.5 * (1 + sc / ma), 0.5 * (1 + tc / ma)}};
}

Vec3 cube_to_direction(int face, Vec2 uv) {
  double sc = 2 * uv.x - 1, tc = 2 * uv.y - 1;
  switch (face) {
    case 0: return {1, -tc, -sc};
    case 1: return {-1, -tc, sc};
    case 2: return {sc, 1, tc};
    case 3: return {sc, -1, -tc};
    case 4: return {sc, -tc, 1};
    default: return {-sc, -tc, -1};
  }
}

Cubemap::Cubemap(int size, const std::function<Vec3(Vec3)>& f) {
  for (int face = 0; face < 6; ++face) {
    Image img(size, size);
    for (int y = 0; y < size; ++y)
      for (int x = 0; x < size; ++x)
        img.at(x, y) = f(normalize(cube_to_direction(face, {(x + 0.5) / size, (y + 0.5) / size})));
    faces_[size_t(face)] = Texture(img);
  }
}

Vec3 Cubemap::sample(Vec3 d) const {
  CubeCoord c = direction_to_cube(d);
  return faces_[size_t(c.face)].bilinear(0, c.uv, Wrap::ClampToEdge);
}

Image Cubemap::cross(Vec3 background) const {
  int s = face(0).width;
  Image out(4 * s, 3 * s, background);
  // Face and the cell of the cross where it goes.
  const int cells[6][3] = {{0, 2, 1}, {1, 0, 1}, {2, 1, 0}, {3, 1, 2}, {4, 1, 1}, {5, 3, 1}};
  for (const auto& c : cells) blit(out, face(c[0]), c[1] * s, c[2] * s);
  return out;
}

// -------------------------------------------------------------------- bump and displacement

Image height_to_normal_map(const Image& h, Vec2 scale) {
  Image out(h.width, h.height);
  auto at = [&](int x, int y) { return h.at((x + h.width) % h.width, (y + h.height) % h.height).x; };
  for (int y = 0; y < h.height; ++y)
    for (int x = 0; x < h.width; ++x) {
      // Central differences, per unit of u and of v.
      double du = (at(x + 1, y) - at(x - 1, y)) * h.width / 2, dv = (at(x, y + 1) - at(x, y - 1)) * h.height / 2;
      Vec3 n = normalize(Vec3(-scale.x * du, -scale.y * dv, 1));
      out.at(x, y) = n * 0.5 + Vec3(0.5);
    }
  return out;
}

Mesh displace(const Mesh& mesh, const Texture& height, double scale) {
  Mesh out = mesh;
  for (size_t i = 0; i < out.positions.size(); ++i)
    out.positions[i] += out.normals[i] * (scale * height.bilinear(0, out.uvs[i], Wrap::Repeat).x);
  compute_vertex_normals(out);
  return out;
}

// ------------------------------------------------------------------------------ solid noise

SolidNoise::SolidNoise(uint64_t seed) {
  // splitmix64, as in the ray tracer.
  uint64_t state = seed;
  auto uniform = [&state] {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return double((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
  };
  for (Vec3& g : g_) {
    // Rejection, a uniform point of the cube [-1, 1]^3 kept only inside the unit ball, so that its
    // direction is uniform.
    Vec3 v;
    do {
      v = Vec3(2 * uniform() - 1, 2 * uniform() - 1, 2 * uniform() - 1);
    } while (dot(v, v) >= 1 || dot(v, v) < 1e-12);
    g = normalize(v);
  }
  for (int i = 0; i < 256; ++i) perm_[size_t(i)] = i;
  for (int i = 255; i > 0; --i) std::swap(perm_[size_t(i)], perm_[size_t(uniform() * (i + 1))]);
}

double SolidNoise::operator()(Vec3 p) const {
  auto w = [](double t) {
    t = std::fabs(t);
    return t < 1 ? (2 * t - 3) * t * t + 1 : 0.0;
  };
  int x0 = int(std::floor(p.x)), y0 = int(std::floor(p.y)), z0 = int(std::floor(p.z));
  double n = 0;
  for (int i = x0; i <= x0 + 1; ++i)
    for (int j = y0; j <= y0 + 1; ++j)
      for (int k = z0; k <= z0 + 1; ++k) {
        Vec3 d(p.x - i, p.y - j, p.z - k);
        n += w(d.x) * w(d.y) * w(d.z) * dot(g_[size_t(phi(i + phi(j + phi(k))))], d);
      }
  return n;
}

double SolidNoise::turbulence(Vec3 p, int octaves) const {
  double t = 0, f = 1;
  for (int i = 0; i < octaves; ++i, f *= 2) t += std::fabs((*this)(p * f)) / f;
  return t;
}

Vec3 stripes(Vec3 p, double w, Vec3 c0, Vec3 c1) { return lerp(c0, c1, (1 + std::sin(kPi * p.x / w)) / 2); }

Vec3 turbulent_stripes(const SolidNoise& noise, Vec3 p, double k1, double k2, double w, int octaves, Vec3 c0,
                       Vec3 c1) {
  return lerp(c0, c1, (1 + std::sin(k1 * p.z + noise.turbulence(p * k2, octaves)) / w) / 2);
}

}  // namespace cg

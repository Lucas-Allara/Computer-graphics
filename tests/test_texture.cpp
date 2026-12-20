// Texture filtering and mipmaps, cubemaps, bump and displacement maps and solid
// noise (FCG chapter 11).
#include <algorithm>
#include <random>

#include "cg/texture.h"
#include "check.h"

using namespace cg;

static std::mt19937 rng(3);
static double rnd() { return std::uniform_real_distribution<double>(0, 1)(rng); }

static Image noise(int w, int h) {
  Image img(w, h);
  for (Vec3& p : img.pixels) p = Vec3(rnd(), rnd(), rnd());
  return img;
}

static void mipmaps() {
  Image base = noise(64, 32);
  Texture t(base);
  CHECK(t.levels() == 7);  // 64x32, 32x16, ..., 2x1, 1x1
  CHECK(t.level(1).width == 32 && t.level(1).height == 16);
  CHECK(t.level(6).width == 1 && t.level(6).height == 1);
  Vec3 mean;
  for (Vec3 p : base.pixels) mean += p;
  mean = mean / double(base.pixels.size());
  CHECK_CLOSE(t.level(6).at(0, 0), mean, 1e-12);  // the last level is the average
}

static void filtering() {
  Image base = noise(8, 8);
  Texture t(base);
  // Bilinear at a texel center returns that texel, halfway between two it averages them.
  CHECK_CLOSE(t.bilinear(0, {2.5 / 8, 5.5 / 8}, Wrap::Repeat), base.at(2, 5), 1e-12);
  CHECK_CLOSE(t.bilinear(0, {3.0 / 8, 5.5 / 8}, Wrap::Repeat), (base.at(2, 5) + base.at(3, 5)) * 0.5, 1e-12);
  CHECK_CLOSE(t.nearest(0, {2.9 / 8, 5.1 / 8}, Wrap::Repeat), base.at(2, 5), 0);
  // Wrapping. Repeat ignores the integer part, clamp sticks to the border, mirror reflects.
  CHECK_CLOSE(t.bilinear(0, {0.3 + 1, 0.6 - 2}, Wrap::Repeat), t.bilinear(0, {0.3, 0.6}, Wrap::Repeat), 1e-12);
  CHECK_CLOSE(t.nearest(0, {1.7, 0.5 / 8}, Wrap::ClampToEdge), base.at(7, 0), 0);
  CHECK_CLOSE(t.nearest(0, {1 + 0.5 / 8, 0.5 / 8}, Wrap::MirroredRepeat), base.at(7, 0), 0);
  CHECK_CLOSE(t.nearest(0, {-0.5 / 8, 0.5 / 8}, Wrap::MirroredRepeat), base.at(0, 0), 0);
}

static void level_of_detail() {
  Texture t(noise(256, 256));
  CHECK_NEAR(t.lod({1.0 / 256, 0}, {0, 1.0 / 256}), 0, 1e-12);  // one texel per pixel
  CHECK_NEAR(t.lod({4.0 / 256, 0}, {0, 4.0 / 256}), 2, 1e-12);  // four texels per pixel
  CHECK(t.lod({0.25 / 256, 0}, {0, 0.25 / 256}) < 0);           // magnification
  Vec2 uv(0.37, 0.81);
  CHECK_CLOSE(t.trilinear(3, uv, Wrap::Repeat), t.bilinear(3, uv, Wrap::Repeat), 1e-12);
  Vec3 mid = (t.bilinear(3, uv, Wrap::Repeat) + t.bilinear(4, uv, Wrap::Repeat)) * 0.5;
  CHECK_CLOSE(t.trilinear(3.5, uv, Wrap::Repeat), mid, 1e-12);
  // With a square footprint anisotropic filtering takes a single trilinear lookup.
  Sampler aniso{Filter::Anisotropic, Wrap::Repeat, 16}, tri{Filter::Trilinear, Wrap::Repeat, 16};
  Vec2 dx(3.0 / 256, 0), dy(0, 3.0 / 256);
  CHECK_CLOSE(t.sample(uv, dx, dy, aniso), t.sample(uv, dx, dy, tri), 1e-12);
  // A uniform texture is returned unchanged by every filter.
  Texture flat(Image(16, 16, Vec3(0.3, 0.6, 0.9)));
  for (Filter f : {Filter::Nearest, Filter::Bilinear, Filter::Trilinear, Filter::Anisotropic})
    CHECK_CLOSE(flat.sample({0.2, 0.7}, {0.4, 0.05}, {0.01, 0.02}, Sampler{f, Wrap::Repeat, 16}), Vec3(0.3, 0.6, 0.9),
                1e-12);
}

static void coordinates() {
  Image c = checkerboard(64, 8, Vec3(1.0), Vec3(0.0));
  CHECK_CLOSE(c.at(0, 0), Vec3(1.0), 0);
  CHECK_CLOSE(c.at(8, 0), Vec3(0.0), 0);
  CHECK_CLOSE(planar_uv({-1, 1, 0}), Vec2(0, 0), 0);
  CHECK_CLOSE(planar_uv({1, -1, 0}), Vec2(1, 1), 0);
  CHECK_NEAR(spherical_uv({0, 1, 0}).y, 0, 1e-15);  // north pole at the top
  CHECK_NEAR(spherical_uv({0, -1, 0}).y, 1, 1e-15);
  CHECK_NEAR(cylindrical_uv({0, 0, 1}).x, 0.5, 1e-15);
}

static void cubemaps() {
  // FCG 11.2.1. One point of each face against the formula of the book for it, and the axes at the
  // centers of their faces.
  struct Case {
    Vec3 d;
    int face;
    Vec2 uv;
  };
  Case cases[] = {{{2, 0.4, 0.6}, 0, {0.35, 0.4}},  {{-2, 0.4, 0.6}, 1, {0.65, 0.4}}, {{0.4, 2, 0.6}, 2, {0.6, 0.65}},
                  {{0.4, -2, 0.6}, 3, {0.6, 0.35}}, {{0.4, 0.6, 2}, 4, {0.6, 0.35}}, {{0.4, 0.6, -2}, 5, {0.4, 0.35}}};
  for (const Case& c : cases) {
    CubeCoord got = direction_to_cube(c.d);
    CHECK(got.face == c.face);
    CHECK_CLOSE(got.uv, c.uv, 1e-15);
    CHECK_CLOSE(direction_to_cube(c.d * 3.0).uv, c.uv, 1e-15);  // only the direction matters
  }
  Vec3 axes[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  for (int f = 0; f < 6; ++f) {
    CubeCoord c = direction_to_cube(axes[f]);
    CHECK(c.face == f);
    CHECK_CLOSE(c.uv, Vec2(0.5, 0.5), 0);
  }
  // cube_to_direction inverts it, and a smooth function stored in a cubemap comes back from it.
  double worst_inverse = 0, worst_sample = 0;
  auto f = [](Vec3 d) { return d * 0.5 + Vec3(0.5); };
  Cubemap cube(64, f);
  for (int i = 0; i < 2000; ++i) {
    Vec3 d = normalize(Vec3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1));
    CubeCoord c = direction_to_cube(d);
    worst_inverse = std::max(worst_inverse, check::dist(normalize(cube_to_direction(c.face, c.uv)), d));
    worst_sample = std::max(worst_sample, check::dist(cube.sample(d), f(d)));
  }
  CHECK(worst_inverse < 1e-14);
  CHECK(worst_sample < 0.02);
  // In the cross, the +z face is the second cell of the middle row.
  Image cross = cube.cross(Vec3(1.0));
  CHECK(cross.width == 4 * 64 && cross.height == 3 * 64);
  CHECK_CLOSE(cross.at(64 + 31, 64 + 31), cube.face(4).at(31, 31), 0);
  CHECK_CLOSE(cross.at(5, 5), Vec3(1.0), 0);  // no face there
}

static void bump_and_displacement() {
  // FCG 11.4.2. A flat height field leaves the normal along the surface normal, (0, 0, 1), stored as
  // (0.5, 0.5, 1). A ramp that rises by a per unit of u leans it towards -u, n ~ (-scale.x a, 0, 1).
  Image flat(16, 16, Vec3(0.3));
  bool all_up = true;
  for (Vec3 p : height_to_normal_map(flat, {2, 2}).pixels) all_up &= check::dist(p, Vec3(0.5, 0.5, 1)) < 1e-15;
  CHECK(all_up);
  const int n = 32;
  double a = 0.25, scale = 2;
  Image ramp(n, n);
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) ramp.at(x, y) = Vec3(a * (x + 0.5) / n);
  Image normals = height_to_normal_map(ramp, {scale, 3 * scale});
  Vec3 expected = normalize(Vec3(-scale * a, 0, 1)) * 0.5 + Vec3(0.5);
  CHECK_CLOSE(normals.at(10, 7), expected, 1e-12);
  CHECK_CLOSE(normals.at(20, 30), expected, 1e-12);

  // FCG 11.4.3. A constant height moves the unit sphere out to radius 1 + scale h.
  Mesh sphere = make_uv_sphere(32, 16);
  Texture h(Image(4, 4, Vec3(0.7)));
  Mesh moved = displace(sphere, h, 0.5);
  double worst = 0;
  for (Vec3 p : moved.positions) worst = std::max(worst, std::fabs(length(p) - 1.35));
  CHECK(worst < 1e-12);
  CHECK(moved.normals.size() == moved.positions.size());
}

static void solid_noise() {
  // FCG 11.5.2. The noise is zero at the lattice points, where the own term has a zero offset and
  // the weights of the others are w(1) = 0, continuous across the faces of the cells and depends on
  // the seed.
  SolidNoise noise(7), other(8);
  bool zero = true;
  for (int i = -3; i <= 3; ++i)
    for (int j = -3; j <= 3; ++j)
      for (int k = -3; k <= 3; ++k) zero &= noise(Vec3(i, j, k)) == 0;
  CHECK(zero);
  double jump = 0, lo = 0, hi = 0, mean = 0, differs = 0;
  const int samples = 20000;
  for (int s = 0; s < samples; ++s) {
    Vec3 p(rnd() * 20 - 10, rnd() * 20 - 10, rnd() * 20 - 10);
    double v = noise(p);
    lo = std::min(lo, v), hi = std::max(hi, v), mean += v / samples;
    differs = std::max(differs, std::fabs(v - other(p)));
    Vec3 q(std::floor(p.x) + 1, p.y, p.z);  // a point on a face between two cells
    jump = std::max(jump, std::fabs(noise(q - Vec3(1e-9, 0, 0)) - noise(q + Vec3(1e-9, 0, 0))));
  }
  CHECK(jump < 1e-8);
  CHECK(lo > -1 && hi < 1 && hi - lo > 0.8);
  CHECK(std::fabs(mean) < 0.02);
  CHECK(differs > 0.1);
  // FCG 11.5.3, the sum of |n(2^i p)| / 2^i.
  Vec3 p(0.37, -1.21, 2.55);
  CHECK_NEAR(noise.turbulence(p, 1), std::fabs(noise(p)), 0);
  CHECK_NEAR(noise.turbulence(p, 3), std::fabs(noise(p)) + std::fabs(noise(p * 2)) / 2 + std::fabs(noise(p * 4)) / 4,
             1e-15);
  // FCG 11.5.1, the stripes are half way at x = 0 and reach c1 at x = w / 2.
  Vec3 c0(1, 0, 0), c1(0, 0, 1);
  CHECK_CLOSE(stripes({0, 5, 5}, 0.3, c0, c1), Vec3(0.5, 0, 0.5), 1e-15);
  CHECK_CLOSE(stripes({0.15, 5, 5}, 0.3, c0, c1), c1, 1e-15);
  double t = (1 + std::sin(3 * p.z + noise.turbulence(p * 2, 4)) / 1.5) / 2;
  CHECK_CLOSE(turbulent_stripes(noise, p, 3, 2, 1.5, 4, c0, c1), c0 * (1 - t) + c1 * t, 1e-15);
}

int main() {
  mipmaps();
  filtering();
  level_of_detail();
  coordinates();
  cubemaps();
  bump_and_displacement();
  solid_noise();
  return check::summary("texture");
}

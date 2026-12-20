// Textures (FCG chapter 11). Coordinates (u, v) have their origin at the top left
// corner of the image, with u growing to the right and v downwards, and texel (i, j) has its center
// at ((i + 0.5) / width, (j + 0.5) / height).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "cg/image.h"
#include "cg/math.h"
#include "cg/mesh.h"

namespace cg {

enum class Wrap { Repeat, ClampToEdge, MirroredRepeat };
enum class Filter { Nearest, Bilinear, Trilinear, Anisotropic };

struct Sampler {
  Filter filter = Filter::Trilinear;
  Wrap wrap = Wrap::Repeat;
  int max_anisotropy = 16;
};

class Texture {
 public:
  Texture() = default;
  // Builds the mipmap chain, each level half the size of the previous one down to 1 x 1, by
  // averaging blocks of 2 x 2 texels.
  explicit Texture(const Image& base);

  int levels() const { return int(mips_.size()); }
  const Image& level(int i) const { return mips_[i]; }
  int width() const { return mips_[0].width; }
  int height() const { return mips_[0].height; }

  Vec3 texel(int level, int x, int y, Wrap wrap) const;
  Vec3 nearest(int level, Vec2 uv, Wrap wrap) const;
  // Weighted average of the four texels around uv, by the distances to their centers.
  Vec3 bilinear(int level, Vec2 uv, Wrap wrap) const;
  // Bilinear lookups in the two levels around lod, mixed linearly.
  Vec3 trilinear(double lod, Vec2 uv, Wrap wrap) const;
  // Level of detail, log2 of the length in texels of the footprint of a pixel, from the change of
  // uv between neighboring pixels. A negative value means magnification.
  double lod(Vec2 duv_dx, Vec2 duv_dy) const;

  // Without derivatives there is no footprint, so every filter reads level 0, as for
  // magnification.
  Vec3 sample(Vec2 uv, const Sampler& s) const;
  Vec3 sample(Vec2 uv, Vec2 duv_dx, Vec2 duv_dy, const Sampler& s) const;

 private:
  std::vector<Image> mips_;
};

// Procedural textures, so that no image file is needed.
Image checkerboard(int size, int squares, Vec3 a, Vec3 b);
// Colored gradient with grid lines, which makes the distortion of a parametrization visible.
Image uv_grid(int size, int cells);

// Texture coordinate functions for a point given relative to the center of the object.
Vec2 planar_uv(Vec3 p);       // projection along z onto the xy plane, [-1, 1]^2 -> [0, 1]^2
Vec2 spherical_uv(Vec3 p);    // longitude and latitude
Vec2 cylindrical_uv(Vec3 p);  // angle around y and height in [-1, 1]

// Cubemaps (FCG 11.2.1). A direction goes to the face of its coordinate of largest absolute value,
// numbered +x, -x, +y, -y, +z, -z, and to (u, v) on that face by the convention of OpenGL that the
// book gives, phi_{+x} = (1 + (-z, -y) / |x|) / 2, phi_{-x} = (1 + (z, -y) / |x|) / 2,
// phi_{+y} = (1 + (x, z) / |y|) / 2, phi_{-y} = (1 + (x, -z) / |y|) / 2,
// phi_{+z} = (1 + (x, -y) / |z|) / 2 and phi_{-z} = (1 + (-x, -y) / |z|) / 2. Only a division is
// needed, and the distortion is much lower than that of longitude and latitude.
struct CubeCoord {
  int face;
  Vec2 uv;
};
CubeCoord direction_to_cube(Vec3 d);
Vec3 cube_to_direction(int face, Vec2 uv);  // the point of the cube [-1, 1]^3, not unit length

class Cubemap {
 public:
  Cubemap() = default;
  // Six square faces of size x size texels, each the function at the direction of its center.
  Cubemap(int size, const std::function<Vec3(Vec3)>& f);
  // Bilinear inside the face, clamped at its edges.
  Vec3 sample(Vec3 direction) const;
  const Image& face(int i) const { return faces_[size_t(i)].level(0); }
  // The faces unfolded as a horizontal cross (FCG fig. 11.25), -x, +z, +x and -z in the middle row
  // with +y above +z and -y below it, so that neighboring faces share their edges.
  Image cross(Vec3 background) const;

 private:
  std::array<Texture, 6> faces_;
};

// Bump maps (FCG 11.4.2). The normal map in tangent space is the derivative of the height field,
// n = normalize(-scale.x dh/du, -scale.y dh/dv, 1), with central differences that wrap around.
// scale is the height of a value of 1 divided by the length on the surface of a unit of u and of v,
// which makes the slopes those of the surface. Heights are read from the red channel, and the
// normals are stored as 0.5 (n + 1).
Image height_to_normal_map(const Image& height, Vec2 scale);

// Displacement maps (FCG 11.4.3). Every vertex moves along its normal by scale times the height at
// its texture coordinates (red channel, bilinear, repeat), and the normals are computed again. The
// mesh has to be fine enough for the detail of the map.
Mesh displace(const Mesh& mesh, const Texture& height, double scale);

// Solid noise of Perlin (1985) as FCG 11.5.2 writes it. n(x, y, z) is the sum over the eight
// lattice points (i, j, k) around the point of w(x - i) w(y - j) w(z - k) G_ijk . (x - i, y - j, z - k),
// with the cubic weight w(t) = 2|t|^3 - 3|t|^2 + 1 for |t| < 1, and G_ijk = G[phi(i + phi(j + phi(k)))]
// a random unit vector from a table of 256, chosen by rejection inside the unit ball, indexed through
// a random permutation phi(i) = P[i mod 256]. The noise is zero at the lattice points and smooth.
class SolidNoise {
 public:
  explicit SolidNoise(uint64_t seed = 1);
  double operator()(Vec3 p) const;
  // FCG 11.5.3, the sum over i < octaves of |n(2^i p)| / 2^i, copies of the noise at growing
  // frequencies and shrinking amplitudes.
  double turbulence(Vec3 p, int octaves) const;
  // The tables G and P, for copies of the noise on the GPU.
  const std::array<Vec3, 256>& gradients() const { return g_; }
  const std::array<int, 256>& permutation() const { return perm_; }

 private:
  int phi(int i) const { return perm_[size_t(((i % 256) + 256) % 256)]; }
  std::array<Vec3, 256> g_;
  std::array<int, 256> perm_;
};

// Stripe textures of FCG 11.5.1 and 11.5.3. stripes blends from c0 to c1 with
// t = (1 + sin(pi x / w)) / 2, and turbulent_stripes shifts the phase of stripes along z by the
// turbulence, t = (1 + sin(k1 z + turbulence(k2 p)) / w) / 2, so that w >= 1 lowers the contrast.
// Both return (1 - t) c0 + t c1.
Vec3 stripes(Vec3 p, double w, Vec3 c0, Vec3 c1);
Vec3 turbulent_stripes(const SolidNoise& noise, Vec3 p, double k1, double k2, double w, int octaves, Vec3 c0,
                       Vec3 c1);

}  // namespace cg

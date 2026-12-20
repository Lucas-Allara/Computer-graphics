// Ray tracing (FCG chapters 4 and 13). For every pixel a ray is generated, the
// closest intersection is found, and the color is computed there, possibly with more rays.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "cg/image.h"
#include "cg/implicit.h"
#include "cg/math.h"
#include "cg/mesh.h"
#include "cg/shading.h"

namespace cg {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// The direction need not be unit length, which instancing relies on (FCG 13.2), but the rays that
// the tracers shade are. time is the instant of the ray inside the shutter interval [0, 1), for
// motion blur.
struct Ray {
  Vec3 origin, direction;
  double time = 0;
  Vec3 at(double t) const { return origin + direction * t; }
};

// Uniform numbers in [0, 1) from splitmix64, one generator per pixel and sample.
class Rng {
 public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return double(next_u64() >> 11) * 0x1.0p-53; }

 private:
  uint64_t state_;
};

// Jittered or stratified sampling (FCG 13.4.1), one uniform point in each cell of an n x n grid
// of [0, 1)^2, ((p + xi) / n, (q + xi') / n).
std::vector<Vec2> jittered(int n, Rng& rng);
// The shuffle of FCG 13.4.2, which takes away the correlation between two sets of samples.
template <class T>
void shuffle(std::vector<T>& v, Rng& rng) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[size_t(rng.uniform() * double(i))]);
}

struct Aabb {
  Vec3 lo{kInfinity}, hi{-kInfinity};
  void expand(Vec3 p) { lo = min(lo, p), hi = max(hi, p); }
  void expand(const Aabb& b) { lo = min(lo, b.lo), hi = max(hi, b.hi); }
  Vec3 center() const { return (lo + hi) * 0.5; }
  double area() const;
  // Slab test, the intersection of the three intervals of t between parallel planes.
  bool hit(const Ray& r, Vec3 inv_dir, double tmin, double tmax) const;
};

// Ray and object intersections. Each returns the smallest t in (tmin, tmax).
bool intersect_sphere(const Ray& r, Vec3 center, double radius, double tmin, double tmax, double& t);
bool intersect_plane(const Ray& r, Vec3 point, Vec3 normal, double tmin, double tmax, double& t);
// Solves origin + t d = a + beta (b - a) + gamma (c - a) by Cramer's rule (FCG 4.4.2), and the hit
// is inside when beta, gamma >= 0 and beta + gamma <= 1.
bool intersect_triangle(const Ray& r, Vec3 a, Vec3 b, Vec3 c, double tmin, double tmax, double& t,
                        double& beta, double& gamma);
// Sphere tracing of a signed distance field. At each step the ray advances the distance to the
// closest surface, which cannot cross any surface, until that distance is below eps. steps receives
// the number of evaluations of the field, whether the ray hits or leaves [tmin, tmax].
bool sphere_trace(const Field& sdf, const Ray& r, double tmin, double tmax, int max_steps, double eps,
                  double& t, int* steps = nullptr);

// Bounding volume hierarchy over the triangles of a mesh, built top-down by splitting each node
// with the surface area heuristic over 16 bins of the centroids.
class Bvh {
 public:
  struct Hit {
    double t;
    uint32_t triangle;
    double beta, gamma;
  };
  struct Stats {
    long box_tests = 0, triangle_tests = 0;
  };
  Bvh() = default;
  explicit Bvh(const Mesh& mesh);
  bool intersect(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats = nullptr) const;
  // Tests every triangle, the reference for the hierarchy.
  bool intersect_brute_force(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats = nullptr) const;
  size_t node_count() const { return nodes_.size(); }
  const Aabb& bounds() const { return nodes_[0].box; }
  // The tree as it is stored, for copying it elsewhere. Node 0 is the root, and a leaf holds the
  // triangles order()[first] to order()[first + count - 1] of the mesh.
  struct Node {
    Aabb box;
    int left = -1, right = -1;  // children, -1 in a leaf
    int first = 0, count = 0;   // triangles of a leaf in order_
  };
  const std::vector<Node>& nodes() const { return nodes_; }
  const std::vector<uint32_t>& order() const { return order_; }

 private:
  int build(int first, int count, int depth);
  bool hit_triangle(uint32_t tri, const Ray& r, double tmin, double tmax, Hit& hit) const;
  // Own copy of the geometry, so that the hierarchy stays valid when the mesh is moved.
  std::vector<Vec3> positions_;
  std::vector<std::array<uint32_t, 3>> triangles_;
  std::vector<Node> nodes_;
  std::vector<uint32_t> order_;
  std::vector<Aabb> tri_box_;
  std::vector<Vec3> tri_center_;
};

struct RtMaterial {
  Vec3 color{0.8};     // diffuse color, kd, also the albedo of the path tracer
  Vec3 ks{0.0};        // specular color of the Phong term
  double shininess = 32;
  double mirror = 0;   // km, fraction of the color taken from the reflected ray
  double gloss = 0;    // side of the square that perturbs the reflected ray (FCG 13.4.4), 0 for a mirror
  double transparency = 0;
  double ior = 1.5;
  // Beer's law (FCG 13.1). The light that crosses a distance s inside the material is multiplied
  // by attenuation^s per channel, so attenuation is the fraction left after one unit.
  Vec3 attenuation{1.0};
  Vec3 emission{0.0};  // radiance emitted, for the path tracer
  // Nondiffuse luminaires (FCG 23.3.3). The radiance leaving at an angle theta' from the normal is
  // emission (e + 1) / 2 cos^(e - 1)(theta'), the Phong-like pattern of the book with its exitance
  // E = pi emission for every exponent e, so that e = 1 is the diffuse emitter.
  double emission_exponent = 1;
  // Reflection models of FCG 24 for the path tracer, in place of the Lambert BRDF of color. The
  // coupled model takes color as the matte reflectance Rm and r0 as the normal reflectance of the
  // polish. Ashikhmin-Shirley takes color as Rd and rs as the normal reflectance of its lobe, with
  // the exponent nu along the tangent cross(y, n), which runs around the y axis, and nv across it.
  enum class Brdf { Lambert, Coupled, AshikhminShirley };
  Brdf brdf = Brdf::Lambert;
  double r0 = 0.05;
  Vec3 rs{0.05};
  double nu = 100, nv = 100;
  double checker = 0;  // size of the squares of a checker on the xz plane, 0 for none
  Vec3 checker_color{0.1};
  // Solid texture (FCG 11.5), the diffuse color as a function of the point, which replaces color
  // and the checker when set.
  std::function<Vec3(Vec3)> solid;
};

// The center moves to center + motion over the shutter interval (FCG 13.4.5), and a ray at time T
// sees it at center + T motion.
struct Sphere {
  Vec3 center;
  double radius;
  int material;
  Vec3 motion{0.0};
};
struct Plane {
  Vec3 point, normal;
  int material;
};
// Parallelogram corner + s edge_u + t edge_v with s, t in [0, 1], facing cross(edge_u, edge_v).
struct Quad {
  Vec3 corner, edge_u, edge_v;
  int material;
};
struct MeshObject {
  Mesh mesh;  // in world coordinates
  Bvh bvh;
  int material;
};

// Constructive solid geometry on rays (FCG 13.3, Roth 1982). Each solid gives the intervals of t
// where the line of the ray is inside it, each end with the outward normal of the surface there,
// and union, intersection and difference combine those lists. At an end that comes from an operand
// whose inside changes the other way than the result's, as the exit from b in a - b, the normal is
// flipped. The hit is the first end of an interval after tmin. Intervals thinner than 1e-9 are
// dropped, the tolerance the book asks for when two solids abut. The last node added is the root.
class Csg {
 public:
  struct Span {
    double t0, t1;
    Vec3 n0, n1;
  };
  int sphere(Vec3 center, double radius);
  int box(Vec3 lo, Vec3 hi);
  int union_of(int a, int b);
  int intersection_of(int a, int b);
  int difference_of(int a, int b);  // a - b
  std::vector<Span> spans(const Ray& r, int node) const;
  bool intersect(const Ray& r, double tmin, double tmax, double& t, Vec3& outward) const;
  int material = 0;

 private:
  enum class Op { Sphere, Box, Union, Intersection, Difference };
  struct Node {
    Op op;
    Vec3 a, b;  // center and (radius, 0, 0) of a sphere, corners of a box
    int left = -1, right = -1;
  };
  int add(const Node& n);
  std::vector<Node> nodes_;
};

class Scene;

// Instancing (FCG 13.2). The geometry is stored once in its own coordinates, and each instance
// keeps the inverse of the matrix that places it. A ray is taken to the coordinates of the object
// with that inverse and without normalizing the direction, so t is the same in both spaces, and
// the normal comes back with the inverse transpose. The instance gives the material, and the
// materials of the object are not used.
struct Instance {
  std::shared_ptr<const Scene> object;
  Mat4 to_object;
  int material;
};
Instance make_instance(std::shared_ptr<const Scene> object, const Mat4& placement, int material);

// Parallelogram light of FCG 13.4.2, the points corner + xi1 edge_a + xi2 edge_b. The Whitted
// tracer takes one point per primary ray as a point light with the whole intensity, so the average
// over the rays of a pixel spreads the light over its area and the shadows get a penumbra.
struct AreaLight {
  Vec3 corner, edge_a, edge_b;
  Vec3 intensity{1.0};
};

struct SurfaceHit {
  double t;
  Vec3 point;
  Vec3 normal;      // unit normal facing the incoming ray
  bool front_face;  // whether the ray arrived from the side the surface faces
  int material;
};

class Scene {
 public:
  std::vector<RtMaterial> materials;
  std::vector<Sphere> spheres;
  std::vector<Plane> planes;
  std::vector<Quad> quads;
  std::vector<MeshObject> meshes;
  std::vector<Csg> solids;
  std::vector<Instance> instances;
  // Optional part of the scene given as a signed distance field, intersected by sphere tracing,
  // with a material chosen per point.
  Field sdf;
  std::function<int(Vec3)> sdf_material;
  double sdf_max_distance = 100;
  int sdf_max_steps = 1024;
  double sdf_epsilon = 1e-5;  // below the offset of secondary rays, so they do not hit their origin

  std::vector<Light> lights;  // point and directional lights of the Whitted tracer
  std::vector<AreaLight> area_lights;
  Vec3 ambient{0.1};
  Vec3 background{0.0};
  const Image* environment = nullptr;  // equirectangular, replaces the background when set

  int add_material(const RtMaterial& m);
  void add_mesh(Mesh mesh, int material);  // the BVH is built here
  bool intersect(const Ray& r, double tmin, double tmax, SurfaceHit& hit) const;
  bool occluded(const Ray& r, double tmin, double tmax) const;
  Vec3 sky(Vec3 direction) const;
  Vec3 material_color(const RtMaterial& m, Vec3 p) const;
};

// Pinhole camera with the basis u, v, w of FCG 4.3. A pixel center (x + 0.5, y + 0.5), with y
// growing downwards, is mapped to the image plane one unit in front of the eye, whose half height
// is tan(fovy / 2). The orthographic camera shoots parallel rays from the plane of the eye.
// Depth of field (FCG 13.4.3). With aperture > 0 the eye becomes a square lens of that side, the
// ray leaves from the point lens of it, in [0, 1)^2, and goes through the point of the pixel on the
// plane at focus_distance, which is the plane in focus.
struct RayCamera {
  Vec3 eye, u, v, w;
  double half_height = 1, aspect = 1;
  bool orthographic = false;
  double aperture = 0, focus_distance = 1;
  static RayCamera look_at(Vec3 eye, Vec3 center, Vec3 up, double fovy, double aspect);
  // (px, py) is a position in pixels, (x + 0.5, y + 0.5) for the center of pixel (x, y).
  Ray generate(double px, double py, int width, int height, Vec2 lens = Vec2(0.5, 0.5)) const;
};

struct WhittedOptions {
  int max_depth = 6;
  bool shadows = true;
  bool reflections = true;
  bool refractions = true;
  Specular model = Specular::BlinnPhong;
  double epsilon = 1e-4;     // offset of secondary rays along the normal
  int samples_per_axis = 1;  // supersampling, n x n rays per pixel on a regular grid
  // Distribution ray tracing (FCG 13.4, Cook et al. 1984). The n x n samples of a pixel are
  // jittered, and each primary ray also gets its point of the area lights, of the lens, of the
  // glossy reflections and of the shutter interval, each taken from its own set of jittered samples
  // and shuffled against the others. Without it every ray uses the center of the light, of the
  // lens and of the glossy square, and time 0.
  bool distribution = false;
  uint64_t seed = 1;
};

// Random numbers of one primary ray in distribution ray tracing, which its bounces reuse.
struct RaySamples {
  Vec2 light{0.5, 0.5}, gloss{0.5, 0.5};
};

// Whitted (1980). The local color is the ambient term plus Phong for every light that a shadow ray
// reaches. The color of a mirror is the mix (1 - km - kt) local + km reflected, where
// FCG 4.8 adds km reflected to the local color instead. Transparent objects take kt times the
// reflected and the refracted rays mixed by the Fresnel factor of Schlick's approximation (FCG
// 13.1), or the reflected ray alone under total internal reflection. When the ray arrives from
// inside an object, after crossing it, the color is attenuated by Beer's law. A glossy reflected
// ray (FCG 13.4.4) is r + a (s.gloss - 0.5) in the basis u, v of the plane perpendicular to r, with
// a the gloss of the material, and gives black when it points below the surface.
Vec3 trace_whitted(const Scene& scene, const Ray& ray, int depth, const WhittedOptions& o,
                   const RaySamples& s = RaySamples());
Image render_whitted(const Scene& scene, const RayCamera& cam, int width, int height, const WhittedOptions& o);

}  // namespace cg

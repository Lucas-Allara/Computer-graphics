#include "cg/raytrace.h"

#include <algorithm>

namespace cg {

// ------------------------------------------------------------------------------ intersections

std::vector<Vec2> jittered(int n, Rng& rng) {
  std::vector<Vec2> s;
  s.reserve(size_t(n) * n);
  for (int q = 0; q < n; ++q)
    for (int p = 0; p < n; ++p) {
      double xi = rng.uniform(), xi2 = rng.uniform();
      s.push_back({(p + xi) / n, (q + xi2) / n});
    }
  return s;
}

double Aabb::area() const {
  Vec3 d = max(hi - lo, Vec3(0.0));
  return 2 * (d.x * d.y + d.y * d.z + d.z * d.x);
}

bool Aabb::hit(const Ray& r, Vec3 inv, double tmin, double tmax) const {
  for (int a = 0; a < 3; ++a) {
    double t0 = (lo[a] - r.origin[a]) * inv[a], t1 = (hi[a] - r.origin[a]) * inv[a];
    if (t0 > t1) std::swap(t0, t1);
    tmin = std::max(tmin, t0);
    tmax = std::min(tmax, t1);
    if (tmax < tmin) return false;
  }
  return true;
}

bool intersect_sphere(const Ray& r, Vec3 c, double radius, double tmin, double tmax, double& t) {
  // |o + t d - c|^2 = R^2 is a quadratic in t.
  Vec3 oc = r.origin - c;
  double a = dot(r.direction, r.direction), b = dot(oc, r.direction), k = dot(oc, oc) - radius * radius;
  double disc = b * b - a * k;
  if (disc < 0) return false;
  double s = std::sqrt(disc);
  for (double root : {(-b - s) / a, (-b + s) / a})
    if (root > tmin && root < tmax) {
      t = root;
      return true;
    }
  return false;
}

bool intersect_plane(const Ray& r, Vec3 point, Vec3 n, double tmin, double tmax, double& t) {
  double den = dot(r.direction, n);
  if (std::fabs(den) < 1e-15) return false;
  double root = dot(point - r.origin, n) / den;
  if (root <= tmin || root >= tmax) return false;
  t = root;
  return true;
}

bool intersect_triangle(const Ray& r, Vec3 pa, Vec3 pb, Vec3 pc, double tmin, double tmax, double& t,
                        double& beta, double& gamma) {
  // The 3 x 3 system of FCG 4.4.2 with the names of the book.
  double a = pa.x - pb.x, b = pa.y - pb.y, c = pa.z - pb.z;
  double d = pa.x - pc.x, e = pa.y - pc.y, f = pa.z - pc.z;
  double g = r.direction.x, h = r.direction.y, i = r.direction.z;
  double j = pa.x - r.origin.x, k = pa.y - r.origin.y, l = pa.z - r.origin.z;
  double eihf = e * i - h * f, gfdi = g * f - d * i, dheg = d * h - e * g;
  double M = a * eihf + b * gfdi + c * dheg;
  if (M == 0) return false;
  double akjb = a * k - j * b, jcal = j * c - a * l, blkc = b * l - k * c;
  double tt = -(f * akjb + e * jcal + d * blkc) / M;
  if (tt <= tmin || tt >= tmax) return false;
  double gg = (i * akjb + h * jcal + g * blkc) / M;
  if (gg < 0 || gg > 1) return false;
  double bb = (j * eihf + k * gfdi + l * dheg) / M;
  if (bb < 0 || bb > 1 - gg) return false;
  t = tt;
  beta = bb;
  gamma = gg;
  return true;
}

bool sphere_trace(const Field& sdf, const Ray& r, double tmin, double tmax, int max_steps, double eps,
                  double& t, int* steps) {
  double s = tmin;
  for (int k = 0; k < max_steps; ++k) {
    double d = sdf(r.at(s));
    if (d < eps) {
      t = s;
      if (steps) *steps = k + 1;
      return true;
    }
    s += d;
    if (s >= tmax) {
      if (steps) *steps = k + 1;
      return false;
    }
  }
  if (steps) *steps = max_steps;
  return false;
}

// ------------------------------------------------------------------------------------- BVH

Bvh::Bvh(const Mesh& mesh) : positions_(mesh.positions), triangles_(mesh.triangles) {
  size_t n = triangles_.size();
  order_.resize(n);
  tri_box_.resize(n);
  tri_center_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    order_[i] = uint32_t(i);
    for (uint32_t v : triangles_[i]) tri_box_[i].expand(positions_[v]);
    tri_center_[i] = tri_box_[i].center();
  }
  if (n > 0) build(0, int(n), 0);
}

int Bvh::build(int first, int count, int depth) {
  int id = int(nodes_.size());
  nodes_.push_back(Node());
  Aabb box, cbox;
  for (int i = first; i < first + count; ++i) {
    box.expand(tri_box_[order_[i]]);
    cbox.expand(tri_center_[order_[i]]);
  }
  nodes_[id].box = box;
  auto make_leaf = [&] {
    nodes_[id].first = first;
    nodes_[id].count = count;
    return id;
  };
  if (count <= 2 || depth > 48) return make_leaf();
  Vec3 ext = cbox.hi - cbox.lo;
  int axis = ext.x > ext.y ? (ext.x > ext.z ? 0 : 2) : (ext.y > ext.z ? 1 : 2);
  if (ext[axis] <= 0) return make_leaf();

  // Binned surface area heuristic. The expected cost of a split is proportional to
  // area(left) * count(left) + area(right) * count(right).
  const int kBins = 16;
  Aabb bin_box[kBins];
  int bin_count[kBins] = {};
  auto bin_of = [&](uint32_t t) {
    int b = int(kBins * (tri_center_[t][axis] - cbox.lo[axis]) / ext[axis]);
    return std::min(b, kBins - 1);
  };
  for (int i = first; i < first + count; ++i) {
    int b = bin_of(order_[i]);
    bin_box[b].expand(tri_box_[order_[i]]);
    ++bin_count[b];
  }
  double best = kInfinity;
  int best_split = -1;
  for (int s = 1; s < kBins; ++s) {
    Aabb l, r;
    int nl = 0, nr = 0;
    for (int b = 0; b < s; ++b) l.expand(bin_box[b]), nl += bin_count[b];
    for (int b = s; b < kBins; ++b) r.expand(bin_box[b]), nr += bin_count[b];
    if (nl == 0 || nr == 0) continue;
    double cost = l.area() * nl + r.area() * nr;
    if (cost < best) best = cost, best_split = s;
  }
  if (best_split < 0 || (count <= 8 && best >= box.area() * count)) return make_leaf();
  uint32_t* mid = std::partition(order_.data() + first, order_.data() + first + count,
                                 [&](uint32_t t) { return bin_of(t) < best_split; });
  int nl = int(mid - (order_.data() + first));
  int left = build(first, nl, depth + 1);
  int right = build(first + nl, count - nl, depth + 1);
  nodes_[id].left = left;
  nodes_[id].right = right;
  return id;
}

bool Bvh::hit_triangle(uint32_t tri, const Ray& r, double tmin, double tmax, Hit& hit) const {
  const auto& t = triangles_[tri];
  double tt, b, g;
  if (!intersect_triangle(r, positions_[t[0]], positions_[t[1]], positions_[t[2]], tmin, tmax, tt, b, g))
    return false;
  hit = {tt, tri, b, g};
  return true;
}

bool Bvh::intersect(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats) const {
  if (nodes_.empty()) return false;
  Vec3 inv(1.0 / r.direction.x, 1.0 / r.direction.y, 1.0 / r.direction.z);
  int stack[128], top = 0;
  stack[top++] = 0;
  bool found = false;
  while (top > 0) {
    const Node& n = nodes_[stack[--top]];
    if (stats) ++stats->box_tests;
    if (!n.box.hit(r, inv, tmin, tmax)) continue;
    if (n.left < 0) {
      for (int i = n.first; i < n.first + n.count; ++i) {
        if (stats) ++stats->triangle_tests;
        Hit h;
        if (hit_triangle(order_[i], r, tmin, tmax, h)) {
          hit = h;
          tmax = h.t;  // later hits must be closer
          found = true;
        }
      }
    } else {
      stack[top++] = n.right;
      stack[top++] = n.left;
    }
  }
  return found;
}

bool Bvh::intersect_brute_force(const Ray& r, double tmin, double tmax, Hit& hit, Stats* stats) const {
  bool found = false;
  for (uint32_t i = 0; i < triangles_.size(); ++i) {
    if (stats) ++stats->triangle_tests;
    Hit h;
    if (hit_triangle(i, r, tmin, tmax, h)) {
      hit = h;
      tmax = h.t;
      found = true;
    }
  }
  return found;
}

// -------------------------------------------------------------------------------------- CSG

int Csg::add(const Node& n) {
  nodes_.push_back(n);
  return int(nodes_.size()) - 1;
}
int Csg::sphere(Vec3 center, double radius) { return add({Op::Sphere, center, Vec3(radius, 0, 0)}); }
int Csg::box(Vec3 lo, Vec3 hi) { return add({Op::Box, lo, hi}); }
int Csg::union_of(int a, int b) { return add({Op::Union, {}, {}, a, b}); }
int Csg::intersection_of(int a, int b) { return add({Op::Intersection, {}, {}, a, b}); }
int Csg::difference_of(int a, int b) { return add({Op::Difference, {}, {}, a, b}); }

std::vector<Csg::Span> Csg::spans(const Ray& r, int id) const {
  const Node& nd = nodes_[id];
  std::vector<Span> out;
  if (nd.op == Op::Sphere) {
    // The two roots of the quadratic of intersect_sphere bound the interval inside.
    Vec3 oc = r.origin - nd.a;
    double radius = nd.b.x;
    double a = dot(r.direction, r.direction), b = dot(oc, r.direction), k = dot(oc, oc) - radius * radius;
    double disc = b * b - a * k;
    if (disc > 0) {
      double s = std::sqrt(disc), t0 = (-b - s) / a, t1 = (-b + s) / a;
      out.push_back({t0, t1, (r.at(t0) - nd.a) / radius, (r.at(t1) - nd.a) / radius});
    }
    return out;
  }
  if (nd.op == Op::Box) {
    // Slab test that remembers the face where the ray enters and the one where it leaves.
    double t0 = -kInfinity, t1 = kInfinity;
    Vec3 n0, n1;
    for (int ax = 0; ax < 3; ++ax) {
      double inv = 1.0 / r.direction[ax];
      double ta = (nd.a[ax] - r.origin[ax]) * inv, tb = (nd.b[ax] - r.origin[ax]) * inv;
      Vec3 na, nb;  // outward normals of the faces at lo and at hi
      na[ax] = -1;
      nb[ax] = 1;
      if (ta > tb) std::swap(ta, tb), std::swap(na, nb);
      if (ta > t0) t0 = ta, n0 = na;
      if (tb < t1) t1 = tb, n1 = nb;
    }
    if (t0 < t1) out.push_back({t0, t1, n0, n1});
    return out;
  }
  // Sweep over the ends of the intervals of both operands, in order of t, keeping whether the ray
  // is inside each one and inside the result.
  struct End {
    double t;
    bool enter, from_b;
    Vec3 n;
  };
  std::vector<End> ends;
  for (int side = 0; side < 2; ++side)
    for (const Span& s : spans(r, side ? nd.right : nd.left)) {
      ends.push_back({s.t0, true, side == 1, s.n0});
      ends.push_back({s.t1, false, side == 1, s.n1});
    }
  std::stable_sort(ends.begin(), ends.end(), [](const End& x, const End& y) { return x.t < y.t; });
  bool in_a = false, in_b = false, in = false;
  Span cur{};
  for (const End& e : ends) {
    (e.from_b ? in_b : in_a) = e.enter;
    bool now = nd.op == Op::Union ? (in_a || in_b) : nd.op == Op::Intersection ? (in_a && in_b) : (in_a && !in_b);
    if (now == in) continue;
    Vec3 n = now == e.enter ? e.n : -e.n;
    if (now) {
      cur.t0 = e.t, cur.n0 = n;
    } else {
      cur.t1 = e.t, cur.n1 = n;
      if (cur.t1 - cur.t0 > 1e-9) out.push_back(cur);
    }
    in = now;
  }
  return out;
}

bool Csg::intersect(const Ray& r, double tmin, double tmax, double& t, Vec3& outward) const {
  if (nodes_.empty()) return false;
  for (const Span& s : spans(r, int(nodes_.size()) - 1))
    for (int end = 0; end < 2; ++end) {
      double te = end ? s.t1 : s.t0;
      if (te <= tmin) continue;
      if (te >= tmax) return false;
      t = te;
      outward = end ? s.n1 : s.n0;
      return true;
    }
  return false;
}

Instance make_instance(std::shared_ptr<const Scene> object, const Mat4& placement, int material) {
  return {std::move(object), inverse(placement), material};
}

// ------------------------------------------------------------------------------------ scene

int Scene::add_material(const RtMaterial& m) {
  materials.push_back(m);
  return int(materials.size()) - 1;
}

void Scene::add_mesh(Mesh mesh, int material) {
  Bvh bvh(mesh);
  meshes.push_back({std::move(mesh), std::move(bvh), material});
}

bool Scene::intersect(const Ray& r, double tmin, double tmax, SurfaceHit& hit) const {
  bool found = false;
  Vec3 outward;
  double t;
  for (const Sphere& s : spheres) {
    Vec3 center = s.center + s.motion * r.time;
    if (intersect_sphere(r, center, s.radius, tmin, tmax, t)) {
      tmax = t, found = true;
      hit.material = s.material;
      outward = (r.at(t) - center) / s.radius;
    }
  }
  for (const Plane& p : planes)
    if (intersect_plane(r, p.point, p.normal, tmin, tmax, t)) {
      tmax = t, found = true;
      hit.material = p.material;
      outward = p.normal;
    }
  for (const Quad& q : quads) {
    Vec3 n = cross(q.edge_u, q.edge_v);
    if (!intersect_plane(r, q.corner, n, tmin, tmax, t)) continue;
    Vec3 d = r.at(t) - q.corner, w = n / dot(n, n);
    double s = dot(w, cross(d, q.edge_v)), u = dot(w, cross(q.edge_u, d));
    if (s < 0 || s > 1 || u < 0 || u > 1) continue;
    tmax = t, found = true;
    hit.material = q.material;
    outward = normalize(n);
  }
  for (const MeshObject& m : meshes) {
    Bvh::Hit h;
    if (!m.bvh.intersect(r, tmin, tmax, h)) continue;
    tmax = h.t, found = true;
    hit.material = m.material;
    const auto& tri = m.mesh.triangles[h.triangle];
    if (m.mesh.normals.empty()) {
      outward = face_normal(m.mesh, h.triangle);
    } else {
      // Interpolated vertex normals, the shading normal of a smooth mesh.
      double a = 1 - h.beta - h.gamma;
      outward = normalize(m.mesh.normals[tri[0]] * a + m.mesh.normals[tri[1]] * h.beta + m.mesh.normals[tri[2]] * h.gamma);
    }
  }
  for (const Csg& c : solids) {
    Vec3 n;
    if (!c.intersect(r, tmin, tmax, t, n)) continue;
    tmax = t, found = true;
    hit.material = c.material;
    outward = n;
  }
  for (const Instance& in : instances) {
    Ray local{transform_point(in.to_object, r.origin), transform_direction(in.to_object, r.direction), r.time};
    SurfaceHit h;
    if (!in.object->intersect(local, tmin, tmax, h)) continue;
    tmax = h.t, found = true;
    hit.material = in.material;
    Vec3 n = h.front_face ? h.normal : -h.normal;
    outward = normalize(transpose(upper_left(in.to_object)) * n);
  }
  if (sdf) {
    // Sphere tracing steps by distances, so it runs on the unit direction and t is scaled back.
    double len = length(r.direction);
    Ray unit{r.origin, r.direction / len, r.time};
    if (sphere_trace(sdf, unit, tmin * len, std::min(tmax * len, sdf_max_distance), sdf_max_steps, sdf_epsilon, t)) {
      t /= len;
      tmax = t, found = true;
      Vec3 p = r.at(t);
      hit.material = sdf_material ? sdf_material(p) : 0;
      outward = field_normal(sdf, p);
    }
  }
  if (!found) return false;
  hit.t = tmax;
  hit.point = r.at(tmax);
  hit.front_face = dot(r.direction, outward) < 0;
  hit.normal = hit.front_face ? outward : -outward;
  return true;
}

bool Scene::occluded(const Ray& r, double tmin, double tmax) const {
  SurfaceHit h;
  return intersect(r, tmin, tmax, h);
}

Vec3 Scene::sky(Vec3 d) const { return environment ? sample_equirect(*environment, d) : background; }

Vec3 Scene::material_color(const RtMaterial& m, Vec3 p) const {
  if (m.solid) return m.solid(p);
  if (m.checker <= 0) return m.color;
  bool odd = (int(std::floor(p.x / m.checker)) + int(std::floor(p.z / m.checker))) & 1;
  return odd ? m.checker_color : m.color;
}

RayCamera RayCamera::look_at(Vec3 eye, Vec3 center, Vec3 up, double fovy, double aspect) {
  RayCamera c;
  c.eye = eye;
  c.w = normalize(eye - center);
  c.u = normalize(cross(up, c.w));
  c.v = cross(c.w, c.u);
  c.half_height = std::tan(0.5 * fovy);
  c.aspect = aspect;
  return c;
}

Ray RayCamera::generate(double px, double py, int width, int height, Vec2 lens) const {
  double x = (2 * px / width - 1) * half_height * aspect;
  double y = (1 - 2 * py / height) * half_height;
  if (orthographic) return {eye + u * x + v * y, -w};
  Vec3 d = u * x + v * y - w;
  if (aperture <= 0) return {eye, normalize(d)};
  // s is the point of the pixel on the focus plane and e the point of the lens (FCG fig. 13.16).
  Vec3 s = eye + d * focus_distance;
  Vec3 e = eye + u * ((lens.x - 0.5) * aperture) + v * ((lens.y - 0.5) * aperture);
  return {e, normalize(s - e)};
}

// ---------------------------------------------------------------------------------- Whitted

namespace {

double schlick(double cosine, double n1, double n2) {
  double r0 = (n1 - n2) / (n1 + n2);
  r0 *= r0;
  return r0 + (1 - r0) * std::pow(1 - cosine, 5);
}

}  // namespace

Vec3 trace_whitted(const Scene& scene, const Ray& ray, int depth, const WhittedOptions& o, const RaySamples& s) {
  SurfaceHit h;
  if (!scene.intersect(ray, 0, kInfinity, h)) return scene.sky(ray.direction);
  const RtMaterial& m = scene.materials[h.material];
  Vec3 kd = scene.material_color(m, h.point);
  Material phong{kd, kd, m.ks, m.shininess};
  Vec3 n = h.normal, v = -ray.direction;
  // Beer's law, for the distance h.t that the ray crossed inside the object.
  Vec3 beer(1.0);
  if (!h.front_face)
    beer = Vec3(std::pow(m.attenuation.x, h.t), std::pow(m.attenuation.y, h.t), std::pow(m.attenuation.z, h.t));

  Vec3 local = scene.ambient * kd + m.emission;
  for (const Light& light : scene.lights) {
    LightSample ls = sample_light(light, h.point);
    if (o.shadows && scene.occluded({h.point + n * o.epsilon, ls.l, ray.time}, 0, ls.distance)) continue;
    local += phong_term(phong, n, ls.l, v, ls.intensity, o.model);
  }
  for (const AreaLight& light : scene.area_lights) {
    Vec3 to = light.corner + light.edge_a * s.light.x + light.edge_b * s.light.y - h.point;
    double d = length(to);
    if (o.shadows && scene.occluded({h.point + n * o.epsilon, to / d, ray.time}, 0, d)) continue;
    local += phong_term(phong, n, to / d, v, light.intensity, o.model);
  }
  double km = o.reflections ? m.mirror : 0, kt = o.refractions ? m.transparency : 0;
  if (depth >= o.max_depth || (km == 0 && kt == 0)) return local * beer;

  Vec3 c = local * (1 - km - kt);
  Vec3 r = reflect(ray.direction, n);
  if (m.gloss > 0) {
    Vec3 a, b;
    orthonormal_basis(r, a, b);
    r = normalize(r + a * (m.gloss * (s.gloss.x - 0.5)) + b * (m.gloss * (s.gloss.y - 0.5)));
  }
  Vec3 reflected;
  if (dot(r, n) > 0) reflected = trace_whitted(scene, {h.point + n * o.epsilon, r, ray.time}, depth + 1, o, s);
  c += reflected * km;
  if (kt > 0) {
    double n1 = h.front_face ? 1.0 : m.ior, n2 = h.front_face ? m.ior : 1.0;
    Vec3 t;
    double cos_i = -dot(ray.direction, n);
    if (!refract(ray.direction, n, n1 / n2, t)) {
      c += reflected * kt;  // total internal reflection
    } else {
      double cos = n1 > n2 ? -dot(t, n) : cos_i;
      double fr = schlick(cos, n1, n2);
      Vec3 refracted = trace_whitted(scene, {h.point - n * o.epsilon, t, ray.time}, depth + 1, o, s);
      c += (reflected * fr + refracted * (1 - fr)) * kt;
    }
  }
  return c * beer;
}

Image render_whitted(const Scene& scene, const RayCamera& cam, int width, int height, const WhittedOptions& o) {
  Image img(width, height);
  int n = std::max(1, o.samples_per_axis), count = n * n;
#pragma omp parallel for schedule(dynamic)
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      Vec3 c;
      if (!o.distribution) {
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i)
            c += trace_whitted(scene, cam.generate(x + (i + 0.5) / n, y + (j + 0.5) / n, width, height), 0, o);
      } else {
        // The sets of FCG 13.4.2, one per effect, shuffled so that the k-th sample of each is
        // independent of the k-th of the others. The shutter times are stratified in count bins.
        Rng rng(o.seed * 0x9E3779B97F4A7C15ull + uint64_t(y) * uint64_t(width) + uint64_t(x));
        std::vector<Vec2> pixel = jittered(n, rng), light = jittered(n, rng), lens = jittered(n, rng),
                          gloss = jittered(n, rng);
        std::vector<double> time(count);
        for (int k = 0; k < count; ++k) time[k] = (k + rng.uniform()) / count;
        shuffle(light, rng);
        shuffle(lens, rng);
        shuffle(gloss, rng);
        shuffle(time, rng);
        for (int k = 0; k < count; ++k) {
          Ray r = cam.generate(x + pixel[k].x, y + pixel[k].y, width, height, lens[k]);
          r.time = time[k];
          c += trace_whitted(scene, r, 0, o, {light[k], gloss[k]});
        }
      }
      img.at(x, y) = c / double(count);
    }
  return img;
}

}  // namespace cg

// The scene as the tracers see it, shared with engine/tracer.cpp. Every object keeps its triangles
// in its own coordinates under the bounding volume hierarchy of cg::Bvh, flattened into one array
// of nodes, and the inverse of the matrix that places it (instancing, FCG 13.2). A ray is taken to
// the coordinates of the object without normalizing its direction, so that t is the same in both.
#include "common.glsl"

layout(local_size_x = 8, local_size_y = 8) in;

const float INF = 1e30;

struct Light {
  vec4 position;  // w = 0 for a direction towards the light, 1 for a position
  vec4 color;     // w = the side of a square light facing down, or the angular radius of a direction
};

struct Instance {
  mat4 to_object;
  mat4 to_world;
  vec4 motion;  // displacement over the shutter interval
  ivec4 info;   // root node, material, casts shadows
};

// An inner node holds its children, a leaf the triangles first to first + count - 1.
struct Node {
  vec3 lo;
  int a;  // left child, or the first triangle of a leaf
  vec3 hi;
  int b;  // count of a leaf, or -1 - the right child
};

struct Vertex {
  vec4 position;  // u in w
  vec4 normal;    // v in w
};

layout(set = 0, binding = 0, std140) uniform Frame {
  vec4 eye;         // w = 1 for an orthographic camera
  vec4 u, v, w;     // basis of the camera, with the half height of the image plane in u.w and the aspect in v.w
  vec4 lens;        // aperture, focus distance, angle of a pixel, tests of the reddest pixel of the cost view
  vec4 display;     // exposure and gamma, which the debug views undo
  vec4 ambient;     // offset of secondary rays in w
  vec4 background;  // environment in w, 0 for the color and 1 for the sky
  ivec4 modes;      // largest depth, effects (1 shadows, 2 reflections, 4 refractions), view, lights
  ivec4 counts;     // objects, samples before this frame, samples in it, image width
  ivec4 path;       // bounces, cosine sampling, light sampling, spheres sampled in their cone
  ivec4 emitting;   // number of emitters
  Light lights[8];
} frame;

layout(set = 0, binding = 7, std430) readonly buffer Instances { Instance instances[]; };
layout(set = 0, binding = 8, std430) readonly buffer Nodes { Node nodes[]; };
// The three vertices of each triangle and its material, -1 for the material of the object.
layout(set = 0, binding = 9, std430) readonly buffer Triangles { ivec4 triangles[]; };
layout(set = 0, binding = 10, std430) readonly buffer Vertices { Vertex vertices[]; };
layout(set = 0, binding = 11, rgba32f) uniform image2D accumulation;
layout(set = 0, binding = 12, rgba16f) uniform writeonly image2D radiance;

// The surfaces that emit, triangles in the world and spheres, each with its share of the power of
// all of them, by which one is drawn.
struct Emitter {
  vec4 a;         // first corner, or the center of a sphere; w = 0 for a triangle, 1 for a sphere
  vec4 b;         // second corner, or the radius of the sphere in x
  vec4 c;         // third corner
  vec4 emission;  // radiance and the exponent of its pattern
  vec4 power;     // share of the power of this emitter and those before it, and of this one alone
};
layout(set = 0, binding = 13, std430) readonly buffer Emitters { Emitter emitters[]; };

// ------------------------------------------------------------------------------- random numbers

uint rng_state;

// The PCG hash (Jarzynski and Olano 2020), as a generator and to seed it.
uint pcg(uint x) {
  uint s = x * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
void seed(ivec2 pixel, int sample_index) {
  rng_state = pcg(uint(pixel.x) + pcg(uint(pixel.y) + pcg(uint(sample_index))));
}
float rand() {
  rng_state = pcg(rng_state);
  return float(rng_state >> 8) * (1.0 / 16777216.0);
}
vec2 rand2() { return vec2(rand(), rand()); }

// Two unit vectors that complete a right-handed basis with the unit vector w, as
// cg::orthonormal_basis.
void basis(vec3 w, out vec3 a, out vec3 b) {
  a = normalize(abs(w.x) > 0.9 ? cross(w, vec3(0, 1, 0)) : cross(w, vec3(1, 0, 0)));
  b = cross(w, a);
}

// ----------------------------------------------------------------------------------- the camera

// The ray through the point (px, py) of the image, in pixels with y downwards, as
// cg::RayCamera::generate: the pixel lies on the image plane one unit in front of the eye, and with
// an aperture the ray leaves from the point lens of a square lens and crosses the plane in focus at
// the point of the pixel (FCG 13.4.3).
void camera_ray(vec2 pixel, vec2 size, vec2 lens, out vec3 origin, out vec3 direction) {
  float x = (2 * pixel.x / size.x - 1) * frame.u.w * frame.v.w;
  float y = (1 - 2 * pixel.y / size.y) * frame.u.w;
  vec3 u = frame.u.xyz, v = frame.v.xyz, w = frame.w.xyz;
  if (frame.eye.w == 1) {
    origin = frame.eye.xyz + u * x + v * y, direction = -w;
    return;
  }
  vec3 d = u * x + v * y - w;
  origin = frame.eye.xyz, direction = normalize(d);
  float aperture = frame.lens.x;
  if (aperture <= 0) return;
  vec3 s = frame.eye.xyz + d * frame.lens.y;
  origin = frame.eye.xyz + u * ((lens.x - 0.5) * aperture) + v * ((lens.y - 0.5) * aperture);
  direction = normalize(s - origin);
}

// ------------------------------------------------------------------------------- intersections

struct Hit {
  float t;
  int instance;
  int triangle;
  vec2 bary;  // beta and gamma of cg::intersect_triangle
};

// Slab test, the entry into the box when the ray meets it before tmax, or INF.
float box_entry(vec3 lo, vec3 hi, vec3 o, vec3 inv, float tmax) {
  vec3 t0 = (lo - o) * inv, t1 = (hi - o) * inv;
  vec3 near = min(t0, t1), far = max(t0, t1);
  float a = max(max(near.x, near.y), max(near.z, 0));
  float b = min(min(far.x, far.y), min(far.z, tmax));
  return a <= b ? a : INF;
}

// The solution of origin + t d = a + beta (b - a) + gamma (c - a) that cg::intersect_triangle finds
// by Cramer's rule, written with the cross products of Moller and Trumbore.
bool triangle_hit(vec3 o, vec3 d, vec3 a, vec3 b, vec3 c, float tmax, out float t, out vec2 bary) {
  vec3 e1 = b - a, e2 = c - a, p = cross(d, e2);
  float det = dot(e1, p);
  if (det == 0) return false;
  float inv = 1 / det;
  vec3 s = o - a;
  float beta = dot(s, p) * inv;
  if (beta < 0 || beta > 1) return false;
  vec3 q = cross(s, e1);
  float gamma = dot(d, q) * inv;
  if (gamma < 0 || beta + gamma > 1) return false;
  t = dot(e2, q) * inv;
  bary = vec2(beta, gamma);
  return t > 0 && t < tmax;
}

// The closest hit before hit.t, or with any_hit the first one found, for shadow rays, which skip
// the objects that cast no shadows. tests counts the boxes and triangles tested.
bool intersect(vec3 o, vec3 d, float time, bool any_hit, inout Hit hit, inout int tests) {
  bool found = false;
  for (int i = 0; i < frame.counts.x; ++i) {
    Instance ins = instances[i];
    if (any_hit && ins.info.z == 0) continue;
    vec3 oo = (ins.to_object * vec4(o - ins.motion.xyz * time, 1)).xyz;
    vec3 dd = mat3(ins.to_object) * d;
    // A zero component would give 0 * inf in the slab test.
    vec3 inv = 1 / mix(dd, vec3(1e-20), lessThan(abs(dd), vec3(1e-20)));
    int stack[40];
    int top = 0;
    int root = ins.info.x;
    ++tests;
    if (box_entry(nodes[root].lo, nodes[root].hi, oo, inv, hit.t) < INF) stack[top++] = root;
    while (top > 0) {
      Node n = nodes[stack[--top]];
      if (n.b > 0) {
        for (int k = n.a; k < n.a + n.b; ++k) {
          ivec4 tri = triangles[k];
          float t;
          vec2 bary;
          ++tests;
          if (triangle_hit(oo, dd, vertices[tri.x].position.xyz, vertices[tri.y].position.xyz,
                           vertices[tri.z].position.xyz, hit.t, t, bary)) {
            hit.t = t, hit.instance = i, hit.triangle = k, hit.bary = bary;
            found = true;
            if (any_hit) return true;
          }
        }
        continue;
      }
      // The nearer child goes on top of the stack, so that it is opened first.
      int l = n.a, r = -1 - n.b;
      float tl = box_entry(nodes[l].lo, nodes[l].hi, oo, inv, hit.t);
      float tr = box_entry(nodes[r].lo, nodes[r].hi, oo, inv, hit.t);
      tests += 2;
      if (tl > tr) {
        int s = l;
        l = r, r = s;
        float x = tl;
        tl = tr, tr = x;
      }
      if (tr < INF && top < 40) stack[top++] = r;
      if (tl < INF && top < 40) stack[top++] = l;
    }
  }
  return found;
}

bool occluded(vec3 o, vec3 d, float time, float distance) {
  Hit h;
  h.t = distance;
  int tests = 0;
  return intersect(o, d, time, true, h, tests);
}

// ------------------------------------------------------------------------------ the surface

struct Surface {
  vec3 p;       // in the world
  vec3 object;  // in the coordinates of the object, for the mappings and the solid texture
  vec3 n;       // shading normal, facing the ray
  vec3 ng;      // normal of the plane of the triangle, facing the ray
  bool front;   // whether the ray arrived from the side the triangle faces
  int material;
  vec2 st;      // texture coordinates after the mapping and the scale of the material
  vec3 dpds, dpdt;  // derivatives of the point along them, in the world
  float density;    // texture coordinates per unit of length in the world
};

Surface surface(Hit h, vec3 o, vec3 d) {
  Instance ins = instances[h.instance];
  ivec4 tri = triangles[h.triangle];
  Vertex A = vertices[tri.x], B = vertices[tri.y], C = vertices[tri.z];
  float wa = 1 - h.bary.x - h.bary.y, wb = h.bary.x, wc = h.bary.y;
  Surface s;
  s.p = o + d * h.t;
  s.object = A.position.xyz * wa + B.position.xyz * wb + C.position.xyz * wc;
  s.material = tri.w >= 0 ? tri.w : ins.info.y;
  // Normals go back to the world with the inverse transpose of the placement.
  mat3 normal_matrix = transpose(mat3(ins.to_object));
  s.ng = normalize(normal_matrix * cross(B.position.xyz - A.position.xyz, C.position.xyz - A.position.xyz));
  vec3 n = A.normal.xyz * wa + B.normal.xyz * wb + C.normal.xyz * wc;
  s.n = dot(n, n) > 1e-12 ? normalize(normal_matrix * n) : s.ng;
  s.front = dot(s.ng, d) < 0;
  if (!s.front) s.ng = -s.ng, s.n = -s.n;
  if (dot(s.n, d) >= 0) s.n = s.ng;
  // The mapping at the three corners gives the derivatives of the point along the texture
  // coordinates, for the frame of the normal map and the level of detail.
  Material m = materials[s.material];
  vec2 sa = texture_coordinates(m, A.position.xyz, vec2(A.position.w, A.normal.w));
  vec2 sb = texture_coordinates(m, B.position.xyz, vec2(B.position.w, B.normal.w));
  vec2 sc = texture_coordinates(m, C.position.xyz, vec2(C.position.w, C.normal.w));
  vec2 uv = vec2(A.position.w, A.normal.w) * wa + vec2(B.position.w, B.normal.w) * wb + vec2(C.position.w, C.normal.w) * wc;
  s.st = texture_coordinates(m, s.object, uv);
  mat3 placement = mat3(ins.to_world);
  vec3 e1 = placement * (B.position.xyz - A.position.xyz), e2 = placement * (C.position.xyz - A.position.xyz);
  vec2 d1 = sb - sa, d2 = sc - sa;
  float det = d1.x * d2.y - d2.x * d1.y;
  float area = length(cross(e1, e2));
  s.density = area > 0 ? sqrt(abs(det) / area) : 0;
  if (abs(det) > 1e-20) {
    s.dpds = (e1 * d2.y - e2 * d1.y) / det;
    s.dpdt = (e2 * d1.x - e1 * d2.x) / det;
  } else {
    basis(s.n, s.dpds, s.dpdt);
  }
  return s;
}

// The level of detail of a texture of the given size seen by a cone of rays that is width wide at
// the point (ray cones, Akenine-Moller et al. 2019), with the slant of the surface left out.
float level(Surface s, float width, int size) { return log2(max(width * s.density * float(size), 1e-6)); }

// The normal map in the frame of the derivatives along the texture coordinates, as the raster does.
vec3 bump(Surface s, float strength, float lod) {
  vec3 t = s.dpds - s.n * dot(s.n, s.dpds), b = s.dpdt - s.n * dot(s.n, s.dpdt);
  float k = inversesqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
  vec3 m = lookup(normal_map, s.st, lod).xyz * 2 - 1;
  vec3 n = normalize(t * k * m.x * strength + b * k * m.y * strength + s.n * m.z);
  return dot(n, s.ng) > 0 ? n : s.n;
}

// The sky or the background color, at the level of a cone of rays that spreads the given angle.
vec3 sky(vec3 d, float angle) {
  if (frame.background.w == 0) return frame.background.rgb;
  float lod = log2(max(angle * float(textureSize(environment_map, 0).y) / PI, 1e-6));
  return textureLod(environment_map, equirect(d), lod).rgb;
}

// A direction towards light i and its distance, at a random point of its area when it has one.
void sample_light(Light light, vec3 p, out vec3 l, out float distance) {
  float size = light.color.w;
  if (light.position.w == 0) {
    l = normalize(light.position.xyz), distance = INF;
    if (size > 0) {
      // A uniform point of the disk that the cone of the sun cuts at unit distance.
      vec3 a, b;
      basis(l, a, b);
      vec2 r = rand2();
      float radius = tan(size) * sqrt(r.x), phi = 2 * PI * r.y;
      l = normalize(l + (a * cos(phi) + b * sin(phi)) * radius);
    }
    return;
  }
  vec3 q = light.position.xyz;
  if (size > 0) {
    vec2 r = rand2() - 0.5;
    q += vec3(r.x, 0, r.y) * size;
  }
  l = q - p;
  distance = length(l);
  l /= distance;
}

// The pattern of a nondiffuse luminaire, as cg::emission_pattern.
float pattern(float exponent, float c) {
  if (c <= 0) return 0;
  return exponent == 1 ? 1 : (exponent + 1) / 2 * pow(c, exponent - 1);
}

// Draws an emitter in proportion to its power and a point of it seen from p. Returns the direction
// l towards the point and the radiance that arrives from it divided by the density of l in solid
// angle, so that f Le cos / pdf estimates the light reflected, or false when the point faces away
// or, with test, is hidden. A triangle gives a uniform point, density 1 / area turned into solid
// angle by d^2 / cos. A sphere gives a direction uniform in the cone it subtends from p, density
// 1 / (2 pi (1 - cos alpha_max)), or with frame.path.w = 0 a uniform point of its whole area
// (FCG 23.3.2).
bool sample_emitter(vec3 p, float time, bool test, out vec3 l, out vec3 radiance) {
  int count = frame.emitting.x;
  if (count == 0) return false;
  float x = rand();
  int lo = 0, hi = count - 1;
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (emitters[mid].power.x <= x)
      lo = mid + 1;
    else
      hi = mid;
  }
  Emitter e = emitters[lo];
  float share = e.power.y, distance, cos_y;
  if (e.a.w == 0) {
    vec2 r = rand2();
    if (r.x + r.y > 1) r = 1 - r;
    vec3 e1 = e.b.xyz - e.a.xyz, e2 = e.c.xyz - e.a.xyz, cr = cross(e1, e2);
    l = e.a.xyz + e1 * r.x + e2 * r.y - p;
    distance = length(l);
    l /= distance;
    cos_y = -dot(normalize(cr), l);
    radiance = e.emission.rgb * pattern(e.emission.w, cos_y) * (cos_y * 0.5 * length(cr) / (share * distance * distance));
  } else {
    vec3 center = e.a.xyz, to = center - p;
    float radius = e.b.x, d2 = dot(to, to);
    if (d2 <= radius * radius) return false;
    if (frame.path.w == 1) {
      float cos_max = sqrt(1 - radius * radius / d2);
      vec2 r = rand2();
      float cos_a = 1 - r.x + r.x * cos_max, sin_a = sqrt(max(0, 1 - cos_a * cos_a)), phi = 2 * PI * r.y;
      vec3 w = to / sqrt(d2), u, v;
      basis(w, u, v);
      l = u * (cos(phi) * sin_a) + v * (sin(phi) * sin_a) + w * cos_a;
      float b = dot(l, to);
      distance = b - sqrt(max(b * b - d2 + radius * radius, 0));
      cos_y = -dot((p + l * distance - center) / radius, l);
      radiance = e.emission.rgb * pattern(e.emission.w, cos_y) * (2 * PI * (1 - cos_max) / share);
    } else {
      vec2 r = rand2();
      float z = 2 * r.x - 1, phi = 2 * PI * r.y, s = sqrt(max(0, 1 - z * z));
      vec3 n = vec3(s * cos(phi), s * sin(phi), z);
      l = center + n * radius - p;
      distance = length(l);
      l /= distance;
      cos_y = -dot(n, l);
      radiance = e.emission.rgb * pattern(e.emission.w, cos_y) * (cos_y * 4 * PI * radius * radius / (share * distance * distance));
    }
  }
  // The shadow ray stops short of the point: the mesh of a sphere lies inside the true sphere, so
  // it is met at or after the point.
  return cos_y > 0 && !(test && occluded(p, l, time, distance * (1 - 1e-3)));
}

// Debug views write c^gamma / exposure, which the display pass turns back into c.
vec3 raw(vec3 c) { return pow(clamp(c, 0, 1), vec3(frame.display.y)) / frame.display.x; }

vec3 ramp(float x) {
  const vec3 colors[6] = vec3[](vec3(0.1, 0.2, 0.9), vec3(0.1, 0.7, 0.9), vec3(0.2, 0.8, 0.2), vec3(0.95, 0.85, 0.1),
                                vec3(0.95, 0.45, 0.1), vec3(0.85, 0.1, 0.1));
  x = clamp(x, 0, 1) * 5;
  return mix(colors[int(floor(x))], colors[min(int(floor(x)) + 1, 5)], fract(x));
}

// Adds the samples of this frame to those of the pixel and writes their mean.
void accumulate(ivec2 q, vec3 sum, int count) {
  vec4 a = frame.counts.y == 0 ? vec4(0) : imageLoad(accumulation, q);
  a += vec4(sum, float(count));
  imageStore(accumulation, q, a);
  imageStore(radiance, q, vec4(a.rgb / max(a.w, 1), 1));
}

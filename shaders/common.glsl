// What every shader of the engine shares with engine/resources.cpp: the materials, the textures,
// the solid noise and the sky, and the light that one source gives a point under each shading
// model. A shader that includes this file defines FRAGMENT when it can take derivatives along the
// screen, for the level of detail of the textures.

const float PI = 3.14159265358979;

struct Material {
  vec4 color;        // linear kd
  vec4 specular;     // ks and the shininess in w
  ivec4 kinds;       // model, texture, mapping, toon bands
  vec4 params;       // texture scale, bump, mirror, gloss
  vec4 optics;       // transparency, index of refraction, r0 of the coupled model, BRDF
  vec4 attenuation;  // share of the light left after one unit inside
  vec4 emission;     // linear radiance and the exponent of the pattern
  vec4 rs;           // of Ashikhmin-Shirley
  vec4 lobe;         // nu and nv of Ashikhmin-Shirley
};

layout(set = 0, binding = 1, std430) readonly buffer Materials { Material materials[]; };
layout(set = 0, binding = 2, std430) readonly buffer Noise {
  vec4 gradients[256];
  int permutation[256];
};
layout(set = 0, binding = 3) uniform sampler2D checker_map;
layout(set = 0, binding = 4) uniform sampler2D grid_map;
layout(set = 0, binding = 5) uniform sampler2D normal_map;
layout(set = 0, binding = 6) uniform sampler2D environment_map;

const int LAMBERT = 0, PHONG_MODEL = 1, BLINN_PHONG = 2, TOON = 3, GOOCH = 4;
const int NO_TEXTURE = 0, CHECKER = 1, GRID = 2, MARBLE = 3;

// Solid noise of Perlin as cg::SolidNoise computes it, with the same tables.
int phi(int i) { return permutation[i & 255]; }
float weight(float t) {
  t = abs(t);
  return t < 1 ? (2 * t - 3) * t * t + 1 : 0;
}
float noise(vec3 p) {
  ivec3 p0 = ivec3(floor(p));
  float n = 0;
  for (int i = 0; i <= 1; ++i)
    for (int j = 0; j <= 1; ++j)
      for (int k = 0; k <= 1; ++k) {
        ivec3 c = p0 + ivec3(i, j, k);
        vec3 d = p - vec3(c);
        n += weight(d.x) * weight(d.y) * weight(d.z) * dot(gradients[phi(c.x + phi(c.y + phi(c.z)))].xyz, d);
      }
  return n;
}
float turbulence(vec3 p, int octaves) {
  float t = 0, f = 1;
  for (int i = 0; i < octaves; ++i, f *= 2) t += abs(noise(p * f)) / f;
  return t;
}
// cg::turbulent_stripes from white to a quarter of it, with k1 = 6, k2 = 2, w = 1.2 and five octaves.
float marble(vec3 p) {
  float t = (1 + sin(6 * p.z + turbulence(p * 2, 5)) / 1.2) / 2;
  return mix(1.0, 0.25, t);
}

// cg::planar_uv, cg::spherical_uv and cg::cylindrical_uv, for points of the object.
vec2 texture_coordinates(Material m, vec3 object, vec2 uv) {
  int mapping = m.kinds.z;
  if (mapping == 1) uv = vec2(0.5 * (object.x + 1), 0.5 * (1 - object.y));
  if (mapping == 2) {
    vec3 d = normalize(object);
    uv = vec2(0.5 + atan(d.x, d.z) / (2 * PI), acos(clamp(d.y, -1, 1)) / PI);
  }
  if (mapping == 3) uv = vec2(0.5 + atan(object.x, object.z) / (2 * PI), 0.5 * (1 - object.y));
  return uv * m.params.x;
}

// A texel at the level of detail lod, or, in a fragment shader and for a negative lod, at the level
// that the derivatives of uv along the screen give.
vec4 lookup(sampler2D map, vec2 uv, float lod) {
#ifdef FRAGMENT
  if (lod < 0) return texture(map, uv);
#endif
  return textureLod(map, uv, max(lod, 0));
}

vec3 albedo(Material m, vec3 object, vec2 uv, float lod) {
  int kind = m.kinds.y;
  vec3 c = m.color.rgb;
  if (kind == CHECKER) c *= lookup(checker_map, uv, lod).rgb;
  if (kind == GRID) c *= lookup(grid_map, uv, lod).rgb;
  if (kind == MARBLE) c *= marble(object * m.params.x);
  return c;
}


// cg::direction_to_equirect.
vec2 equirect(vec3 d) {
  d = normalize(d);
  return vec2(0.5 + atan(d.x, -d.z) / (2 * PI), acos(clamp(d.y, -1, 1)) / PI);
}

// The light of color c arriving from the direction l, of which the share lit reaches the point,
// added to the terms of kd D + S for a unit normal n facing the viewer, which v points to. The
// models follow cg::phong_term and cg::toon.
void add_light(Material m, vec3 c, vec3 l, float lit, vec3 n, vec3 v, inout vec3 D, inout vec3 S) {
  int model = m.kinds.x;
  float nl = dot(n, l);
  if (nl <= 0 || lit <= 0) return;
  vec3 h = normalize(l + v);
  float alpha = m.specular.w, nh = max(dot(n, h), 0), diffuse = nl, specular = 0;
  if (model == PHONG_MODEL)
    specular = pow(max(dot(reflect(-l, n), v), 0), alpha);
  else if (model == BLINN_PHONG)
    specular = pow(nh, alpha);
  else if (model == TOON) {
    float bands = float(max(m.kinds.w, 1));
    diffuse = floor(nl * bands + 0.5) / bands;
    specular = pow(nh, alpha) > 0.5 ? 1 : 0;
    lit = lit > 0.5 ? 1 : 0;
  }
  D += c * lit * diffuse;
  S += c * lit * m.specular.rgb * specular;
}

// Cool to warm shading (Gooch et al. 1998) towards l, with k_cool = (0, 0, 0.4) + 0.2 kd and
// k_warm = (0.4, 0.4, 0) + 0.6 kd, written as kd D + S. It has no shadows.
void cool_to_warm(vec3 n, vec3 l, out vec3 D, out vec3 S) {
  float kw = 0.5 * (1 + dot(n, l));
  D = vec3(mix(0.2, 0.6, kw));
  S = mix(vec3(0, 0, 0.4), vec3(0.4, 0.4, 0), kw);
}

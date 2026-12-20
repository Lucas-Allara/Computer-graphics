// The blocks that the raster shaders share with engine/raster.cpp, and the shading of a point.
#include "common.glsl"

struct Light {
  vec4 position;  // w = 0 for a direction towards the light, 1 for a position
  vec4 color;
};

layout(set = 0, binding = 0, std140) uniform Frame {
  mat4 view;
  mat4 proj;
  mat4 light;       // world to the clip space of the shadow map
  mat4 sky;         // clip to world directions of a perspective camera, for the background
  vec4 eye;         // w = 0 for an orthographic camera, whose rays go along forward
  vec4 forward;
  vec4 ambient;
  vec4 background;
  vec4 shadow;      // depth bias, normal offset, radius of the filter in texels, size of a texel
  vec4 depth;       // nearest and farthest distance of the scene, display exposure and gamma
  vec4 wire;        // color of the wireframe, and in w the shift of lines towards the camera
  vec4 edge;        // color of silhouettes and creases
  vec4 highlight;   // color and opacity of the selected faces
  ivec4 modes;      // interpolation, view, shadows (index of the light + 1, 0 for none), environment
  ivec4 counts;     // lights
  Light lights[8];
} frame;

layout(set = 0, binding = 7) uniform sampler2DShadow shadow_map;

layout(push_constant) uniform Push {
  mat4 model;
  vec4 normal0, normal1, normal2;  // columns of the normal matrix
  ivec4 info;                      // material of the object, which color of lines
} push;

const int FLAT = 0, GOURAUD = 1, PHONG = 2;

// The sky in the direction d, or the background color. The level of detail comes from the angle
// between the directions of neighboring pixels, since the derivatives of the coordinates jump where
// u wraps around.
vec3 environment(vec3 d) {
  if (frame.modes.w == 0) return frame.background.rgb;
  d = normalize(d);
  vec2 uv = equirect(d);
  float lod = 0;
#ifdef FRAGMENT
  float angle = max(length(dFdx(d)), length(dFdy(d)));
  lod = log2(max(angle * float(textureSize(environment_map, 0).y) / PI, 1e-6));
#endif
  return textureLod(environment_map, uv, lod).rgb;
}

// Share of the light that reaches p, from the shadow map with percentage closer filtering over a
// square of (2 radius + 1)^2 lookups, each a bilinear mix of four comparisons. The depth is
// reversed, so a point is lit when its depth is at least the one stored. Points outside the map, or
// beyond its far plane, have nothing in front of them.
float shadow(vec3 p, vec3 n) {
  vec4 c = frame.light * vec4(p + n * frame.shadow.y, 1);
  vec3 s = c.xyz / c.w;
  vec2 uv = s.xy * 0.5 + 0.5;
  if (any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1))) || s.z > 1) return 1;
  float ref = max(s.z + frame.shadow.x, 0);
  int r = int(frame.shadow.z);
  float sum = 0;
  for (int i = -r; i <= r; ++i)
    for (int j = -r; j <= r; ++j) sum += texture(shadow_map, vec3(uv + vec2(i, j) * frame.shadow.w, ref));
  return sum / float((2 * r + 1) * (2 * r + 1));
}

vec3 towards_light(Light light, vec3 p) {
  return light.position.w == 0 ? normalize(light.position.xyz) : normalize(light.position.xyz - p);
}

vec3 view_direction(vec3 p) { return frame.eye.w == 0 ? -frame.forward.xyz : normalize(frame.eye.xyz - p); }

// The light that reaches a point with unit normal n facing the viewer, which v points to, split as
// kd D + S, so that Gouraud shading can interpolate D and S between the vertices and still read the
// texture at every pixel. Cool to warm shading uses the first light. A mirror mixes (1 - km) of this
// color with km of the environment in the reflected direction.
void lighting(Material m, vec3 p, vec3 n, vec3 v, out vec3 D, out vec3 S) {
  if (m.kinds.x == GOOCH) {
    cool_to_warm(n, frame.counts.x > 0 ? towards_light(frame.lights[0], p) : vec3(0, 1, 0), D, S);
  } else {
    D = frame.ambient.rgb, S = vec3(0);
    for (int i = 0; i < frame.counts.x; ++i) {
      Light light = frame.lights[i];
      vec3 l = towards_light(light, p);
      if (dot(n, l) <= 0) continue;
      add_light(m, light.color.rgb, l, frame.modes.z == i + 1 ? shadow(p, n) : 1, n, v, D, S);
    }
  }
  float km = m.params.z;
  if (km > 0) {
    D *= 1 - km;
    S = (1 - km) * S + km * environment(reflect(-v, n));
  }
}

vec3 shade(Material m, vec3 kd, vec3 p, vec3 n, vec3 v) {
  vec3 D, S;
  lighting(m, p, n, v, D, S);
  return kd * D + S;
}

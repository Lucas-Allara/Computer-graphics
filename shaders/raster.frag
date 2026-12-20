#version 460
#extension GL_GOOGLE_include_directive : require
#define FRAGMENT
#include "raster_common.glsl"

layout(location = 0) in vec3 world;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec3 object;
layout(location = 4) in vec3 gouraud_d;
layout(location = 5) in vec3 gouraud_s;
layout(location = 6) flat in int material;

layout(location = 0) out vec4 out_color;

const int SHADED = 0, NORMALS = 1, COORDINATES = 2, DEPTH = 3, LEVEL = 4;

// Normal map in the frame of the derivatives of the position along the texture coordinates
// (Schüler 2006), which needs no tangents in the mesh. The map stores 0.5 (n + 1) in tangent space,
// and bump scales its slopes.
vec3 bump(vec3 n, vec2 st, float strength) {
  vec3 dp1 = dFdx(world), dp2 = dFdy(world);
  vec2 dst1 = dFdx(st), dst2 = dFdy(st);
  vec3 p2 = cross(dp2, n), p1 = cross(n, dp1);
  vec3 t = p2 * dst1.x + p1 * dst2.x, b = p2 * dst1.y + p1 * dst2.y;
  float s = inversesqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
  vec3 m = texture(normal_map, st).xyz * 2 - 1;
  return normalize(t * s * m.x * strength + b * s * m.y * strength + n * m.z);
}

// Debug views write c^gamma / exposure, which the display pass turns back into c.
vec4 raw(vec3 c) { return vec4(pow(clamp(c, 0, 1), vec3(frame.depth.w)) / frame.depth.z, 1); }

vec3 level_color(float level) {
  const vec3 ramp[6] = vec3[](vec3(0.1, 0.2, 0.9), vec3(0.1, 0.7, 0.9), vec3(0.2, 0.8, 0.2), vec3(0.95, 0.85, 0.1),
                              vec3(0.95, 0.45, 0.1), vec3(0.85, 0.1, 0.1));
  float x = clamp(level, 0, 5);
  return mix(ramp[int(floor(x))], ramp[min(int(floor(x)) + 1, 5)], fract(x));
}

void main() {
  Material m = materials[material];
  vec3 n = normalize(normal);
  if (frame.modes.x == FLAT) {
    vec3 f = normalize(cross(dFdx(world), dFdy(world)));
    n = dot(f, n) < 0 ? -f : f;
  }
  if (!gl_FrontFacing) n = -n;
  vec2 st = texture_coordinates(m, object, uv);
  int view = frame.modes.y;
  if (view == NORMALS) {
    out_color = raw(n * 0.5 + 0.5);
    return;
  }
  if (view == COORDINATES) {
    out_color = raw(vec3(fract(st), 0));
    return;
  }
  if (view == DEPTH) {
    float d = frame.eye.w == 0 ? dot(world - frame.eye.xyz, frame.forward.xyz) : length(world - frame.eye.xyz);
    out_color = raw(vec3(1 - clamp((d - frame.depth.x) / (frame.depth.y - frame.depth.x), 0, 1)));
    return;
  }
  if (view == LEVEL) {
    out_color = raw(level_color(textureQueryLod(checker_map, st).x));
    return;
  }
  if (frame.modes.x == GOURAUD) {
    out_color = vec4(albedo(m, object, st, -1) * gouraud_d + gouraud_s + m.emission.rgb, 1);
    return;
  }
  if (m.params.y > 0) n = bump(n, st, m.params.y);
  out_color = vec4(shade(m, albedo(m, object, st, -1), world, n, view_direction(world)) + m.emission.rgb, 1);
}

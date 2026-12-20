#version 460
#extension GL_GOOGLE_include_directive : require
#include "raster_common.glsl"

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in int in_material;  // -1 for the material of the object

layout(location = 0) out vec3 world;
layout(location = 1) out vec3 normal;
layout(location = 2) out vec2 uv;
layout(location = 3) out vec3 object;
layout(location = 4) out vec3 gouraud_d;
layout(location = 5) out vec3 gouraud_s;
layout(location = 6) flat out int material;

// Gouraud shading computes the light here, at the vertices, and the rasterizer interpolates it;
// the normal faces the viewer, since the side of the triangle is not known yet.
void main() {
  vec4 w = push.model * vec4(in_position, 1);
  world = w.xyz;
  normal = mat3(push.normal0.xyz, push.normal1.xyz, push.normal2.xyz) * in_normal;
  uv = in_uv;
  object = in_position;
  material = in_material >= 0 ? in_material : push.info.x;
  gl_Position = frame.proj * frame.view * w;
  gouraud_d = gouraud_s = vec3(0);
  if (frame.modes.x == GOURAUD) {
    vec3 n = normalize(normal), v = view_direction(world);
    if (dot(n, v) < 0) n = -n;
    lighting(materials[material], world, n, v, gouraud_d, gouraud_s);
  }
}

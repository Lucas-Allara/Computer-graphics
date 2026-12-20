#version 460
#extension GL_GOOGLE_include_directive : require
#define FRAGMENT
#include "raster_common.glsl"

layout(location = 0) in vec2 ndc;
layout(location = 0) out vec4 out_color;

// The environment in the direction of the ray of the pixel. An orthographic camera would see a
// single direction, so the background always uses the rays of a perspective one.
void main() {
  vec4 p = frame.sky * vec4(ndc, 0.5, 1);
  out_color = vec4(environment(p.xyz / p.w - frame.eye.xyz), 1);
}

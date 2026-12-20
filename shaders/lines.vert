#version 460
#extension GL_GOOGLE_include_directive : require
#include "raster_common.glsl"

layout(location = 0) in vec3 in_position;

// Lines over the shaded surface, and the selected faces. The depth test would hide half of the
// lines inside the triangles they border, so their depth moves a little towards the camera; with
// reversed depth that is a factor above 1.
void main() {
  gl_Position = frame.proj * frame.view * push.model * vec4(in_position, 1);
  gl_Position.z *= 1 + frame.wire.w;
}

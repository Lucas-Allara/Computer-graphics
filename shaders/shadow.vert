#version 460
#extension GL_GOOGLE_include_directive : require
#include "raster_common.glsl"

layout(location = 0) in vec3 in_position;

// The depth of the scene seen from the light; the pass has no fragment shader.
void main() { gl_Position = frame.light * push.model * vec4(in_position, 1); }

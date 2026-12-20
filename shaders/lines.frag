#version 460
#extension GL_GOOGLE_include_directive : require
#include "raster_common.glsl"

layout(location = 0) out vec4 out_color;

void main() {
  if (push.info.y == 2)
    out_color = frame.highlight;
  else
    out_color = vec4(push.info.y == 0 ? frame.wire.rgb : frame.edge.rgb, 1);
}

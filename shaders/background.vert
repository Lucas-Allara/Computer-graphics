#version 460

layout(location = 0) out vec2 ndc;

// One triangle that covers the screen, at the far plane.
void main() {
  ndc = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2 - 1;
  gl_Position = vec4(ndc, 0, 1);
}

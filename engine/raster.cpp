#include "raster.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <numeric>

#include "cg/transform.h"

namespace engine {

namespace {

const uint32_t kRasterVert[] =
#include "raster_vert.inc"
    ;
const uint32_t kRasterFrag[] =
#include "raster_frag.inc"
    ;
const uint32_t kShadowVert[] =
#include "shadow_vert.inc"
    ;
const uint32_t kBackgroundVert[] =
#include "background_vert.inc"
    ;
const uint32_t kBackgroundFrag[] =
#include "background_frag.inc"
    ;
const uint32_t kLinesVert[] =
#include "lines_vert.inc"
    ;
const uint32_t kLinesFrag[] =
#include "lines_frag.inc"
    ;

constexpr int kMaxLights = 8;
constexpr uint32_t kShadowSize = 2048;

// The blocks of shaders/raster_common.glsl, in std140 and std430.
struct GpuLight {
  float position[4];  // w = 0 for a direction towards the light, 1 for a position
  float color[4];
};
struct GpuFrame {
  float view[16], proj[16], light[16], sky[16];
  float eye[4], forward[4], ambient[4], background[4], shadow[4], depth[4], wire[4], edge[4], highlight[4];
  int32_t modes[4];  // interpolation, view, shadows, environment
  int32_t counts[4];
  GpuLight lights[kMaxLights];
};
// The vertices of every mesh. A vertex shared by triangles of different materials is copied for
// each, so that the material can travel with the vertex; -1 stands for the material of the object.
struct Vertex {
  float position[3], normal[3], uv[2];
  int32_t material;
};
Vertex vertex(cg::Vec3 p, cg::Vec3 n, cg::Vec2 t, int material) {
  return {{float(p.x), float(p.y), float(p.z)}, {float(n.x), float(n.y), float(n.z)}, {float(t.x), float(t.y)}, material};
}
struct Push {
  float model[16];
  float normal[12];  // the columns of the normal matrix, padded to vec4
  int32_t info[4];   // material, which color of lines
};
static_assert(sizeof(Push) == 128, "push constants beyond the guaranteed 128 bytes");

// A light and its linear color.
struct Lit {
  Light light;
  cg::Vec3 color;
};

// The lights of the scene, then a point light for every object that emits, which the raster cannot
// sample as an area. It sits at the centroid of the triangles that emit, with the light L A / (pi d^2)
// that their area A sends straight ahead to a distance d, the radius of the scene.
std::vector<Lit> raster_lights(const Scene& scene) {
  std::vector<Lit> lights;
  for (const Light& l : scene.lights) lights.push_back({l, linear(l.color) * l.intensity});
  const double d = std::max(scene.bounds().radius(), 0.1);
  for (const Object& o : scene.objects) {
    if (!o.visible) continue;
    double area = 0;
    cg::Vec3 centroid(0.0), power(0.0);
    for (size_t t = 0; t < o.mesh.triangles.size(); ++t) {
      const int k = t < o.face_materials.size() && o.face_materials[t] >= 0 ? o.face_materials[t] : o.material;
      const Material& m = scene.materials[size_t(k)];
      if (m.strength <= 0) continue;
      cg::Vec3 p[3];
      for (int i = 0; i < 3; ++i) p[i] = cg::transform_point(o.transform, o.mesh.positions[o.mesh.triangles[t][size_t(i)]]);
      const double a = 0.5 * cg::length(cg::cross(p[1] - p[0], p[2] - p[0]));
      area += a, centroid += (p[0] + p[1] + p[2]) * (a / 3), power += linear(m.emission) * (m.strength * a);
    }
    if (area <= 0) continue;
    Light l;
    l.type = Light::Point, l.position = centroid / area;
    lights.push_back({l, power / (cg::kPi * d * d)});
  }
  return lights;
}

}  // namespace

cg::Mat4 vulkan(const cg::Mat4& projection) {
  const cg::Mat4 c = cg::Mat4::from_rows({1, 0, 0, 0}, {0, -1, 0, 0}, {0, 0, 0.5, 0.5}, {0, 0, 0, 1});
  return c * projection;
}

cg::Mat4 vulkan_projection(double fovy, double aspect, double near, double far) {
  return vulkan(cg::perspective_fov(fovy, aspect, -near, -far));
}

cg::Mat4 view_matrix(const Camera& c) { return cg::look_at(c.orbit.eye(), c.orbit.target, {0, 1, 0}); }

cg::Mat4 projection(const Camera& c, double aspect) {
  const double near = 0.02, far = 200;
  if (c.projection == 0) return vulkan_projection(c.fovy, aspect, near, far);
  // The same height as the perspective view at the distance of the target.
  const double h = c.orbit.distance * std::tan(c.fovy / 2), w = h * aspect;
  return vulkan(cg::orthographic(-w, w, -h, h, -near, -far));
}

void to_floats(const cg::Mat4& m, float out[16]) {
  for (int i = 0; i < 16; ++i) out[i] = float(m.m[size_t(i)]);
}

Raster::Raster(gpu::Context& gpu, const Resources& resources) : gpu_(gpu), resources_(resources) {
  VkDevice dev = gpu_.device;
  const VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  set_ = gpu::push_set_layout(dev, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sampled, sampled, sampled, sampled, sampled});
  layout_ = gpu::pipeline_layout(dev, set_, sizeof(Push));

  VkShaderModule raster_vert = gpu_.shader(kRasterVert, sizeof(kRasterVert));
  VkShaderModule raster_frag = gpu_.shader(kRasterFrag, sizeof(kRasterFrag));
  VkShaderModule shadow_vert = gpu_.shader(kShadowVert, sizeof(kShadowVert));
  VkShaderModule background_vert = gpu_.shader(kBackgroundVert, sizeof(kBackgroundVert));
  VkShaderModule background_frag = gpu_.shader(kBackgroundFrag, sizeof(kBackgroundFrag));
  VkShaderModule lines_vert = gpu_.shader(kLinesVert, sizeof(kLinesVert));
  VkShaderModule lines_frag = gpu_.shader(kLinesFrag, sizeof(kLinesFrag));
  gpu::GraphicsDesc d;
  d.vert = raster_vert, d.frag = raster_frag, d.layout = layout_;
  d.stride = sizeof(Vertex);
  d.attributes = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
                  {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
                  {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
                  {3, 0, VK_FORMAT_R32_SINT, offsetof(Vertex, material)}};
  d.colors = {VK_FORMAT_R16G16B16A16_SFLOAT};
  d.depth = VK_FORMAT_D32_SFLOAT;
  fill_ = gpu::graphics_pipeline(dev, d);
  d.polygon = VK_POLYGON_MODE_LINE;
  outline_ = gpu::graphics_pipeline(dev, d);

  gpu::GraphicsDesc l = d;
  l.vert = lines_vert, l.frag = lines_frag;
  l.attributes.resize(1);
  wire_ = gpu::graphics_pipeline(dev, l);
  l.polygon = VK_POLYGON_MODE_FILL;
  l.blend = true;
  select_ = gpu::graphics_pipeline(dev, l);
  l.blend = false;
  l.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
  edges_ = gpu::graphics_pipeline(dev, l);

  gpu::GraphicsDesc s;
  s.vert = shadow_vert, s.layout = layout_;
  s.stride = d.stride;
  s.attributes = l.attributes;
  s.depth = VK_FORMAT_D32_SFLOAT;
  s.depth_bias = -1.5f;  // away from the light, which with reversed depth is downwards
  shadow_ = gpu::graphics_pipeline(dev, s);

  gpu::GraphicsDesc b;
  b.vert = background_vert, b.frag = background_frag, b.layout = layout_;
  b.colors = d.colors;
  b.depth = d.depth;
  background_ = gpu::graphics_pipeline(dev, b);
  for (VkShaderModule m : {raster_vert, raster_frag, shadow_vert, background_vert, background_frag, lines_vert, lines_frag})
    vkDestroyShaderModule(dev, m, nullptr);

  const VkSamplerAddressMode clamp = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  shadow_sampler_ = make_sampler(dev, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, 0, clamp, clamp, 1, true);

  shadow_map_ = gpu_.image(kShadowSize, kShadowSize, VK_FORMAT_D32_SFLOAT,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  VkCommandBuffer cb = gpu_.begin_once();
  gpu::transition(cb, shadow_map_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  gpu_.end_once(cb);

  frame_ = gpu_.buffer(sizeof(GpuFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
}

Raster::~Raster() {
  VkDevice dev = gpu_.device;
  vkDeviceWaitIdle(dev);
  for (Mesh& m : meshes_) release(m);
  gpu_.destroy(frame_);
  gpu_.destroy(shadow_map_);
  vkDestroySampler(dev, shadow_sampler_, nullptr);
  for (VkPipeline p : {fill_, outline_, shadow_, background_, wire_, edges_, select_}) vkDestroyPipeline(dev, p, nullptr);
  destroy(highlight_);
  vkDestroyPipelineLayout(dev, layout_, nullptr);
  vkDestroyDescriptorSetLayout(dev, set_, nullptr);
}

const gpu::Buffer& Raster::write(Ring& ring, const void* data, size_t bytes) {
  gpu::Buffer& b = ring.buffers[ring.next];
  ring.next = (ring.next + 1) % 3;
  if (b.size < bytes) {
    vkDeviceWaitIdle(gpu_.device);
    const VkDeviceSize size = std::max<VkDeviceSize>(bytes, 2 * b.size);
    gpu_.destroy(b);
    b = gpu_.buffer(size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, true);
  }
  std::memcpy(b.mapped, data, bytes);
  return b;
}

void Raster::destroy(Ring& ring) {
  for (gpu::Buffer& b : ring.buffers) gpu_.destroy(b);
}

void Raster::release(Mesh& m) {
  gpu_.destroy(m.vertices);
  gpu_.destroy(m.indices);
  gpu_.destroy(m.bsp_vertices);
  destroy(m.edges);
  destroy(m.order);
  m = Mesh();
}

// Uploads the meshes whose version changed.
void Raster::sync(const Scene& scene) {
  bool stale = meshes_.size() != scene.objects.size();
  for (size_t o = 0; o < meshes_.size() && o < scene.objects.size(); ++o) stale |= meshes_[o].version != scene.objects[o].version;
  if (!stale) return;
  vkDeviceWaitIdle(gpu_.device);
  for (size_t o = scene.objects.size(); o < meshes_.size(); ++o) release(meshes_[o]);
  meshes_.resize(scene.objects.size());
  for (size_t o = 0; o < scene.objects.size(); ++o) {
    const cg::Mesh& m = scene.objects[o].mesh;
    Mesh& g = meshes_[o];
    if (g.version == scene.objects[o].version) continue;
    release(g);
    g.version = scene.objects[o].version;
    if (m.triangles.empty()) continue;
    const std::vector<int>& faces = scene.objects[o].face_materials;
    std::map<std::pair<uint32_t, int>, uint32_t> copy;
    std::vector<Vertex> v;
    g.index.clear();
    for (size_t t = 0; t < m.triangles.size(); ++t) {
      const int material = t < faces.size() ? faces[t] : -1;
      for (uint32_t i : m.triangles[t]) {
        auto [it, added] = copy.emplace(std::make_pair(i, material), uint32_t(v.size()));
        if (added)
          v.push_back(vertex(m.positions[i], i < m.normals.size() ? m.normals[i] : cg::Vec3(0, 1, 0),
                             i < m.uvs.size() ? m.uvs[i] : cg::Vec2(0, 0), material));
        g.index.push_back(it->second);
      }
    }
    for (size_t i = 0; i < m.positions.size(); ++i) {
      g.lo = i == 0 ? m.positions[i] : cg::min(g.lo, m.positions[i]);
      g.hi = i == 0 ? m.positions[i] : cg::max(g.hi, m.positions[i]);
    }
    g.vertices = gpu_.upload(v.data(), v.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    g.indices = gpu_.upload(g.index.data(), g.index.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    g.count = uint32_t(g.index.size());
    // Copies of a vertex along the seams of the texture coordinates would make every seam a
    // boundary, so the edges are found on triangles that use one index per position.
    std::map<std::array<double, 3>, uint32_t> first;
    std::vector<uint32_t> same(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); ++i)
      same[i] = first.emplace(std::array<double, 3>{m.positions[i].x, m.positions[i].y, m.positions[i].z}, uint32_t(i)).first->second;
    // feature_edges returns indices of the shared mesh, so any copy of the position in the vertex
    // buffer serves to draw the line.
    g.shared.positions = m.positions;
    g.shared.triangles = m.triangles;
    for (auto& t : g.shared.triangles)
      for (uint32_t& i : t) i = same[i];
    g.copy.assign(m.positions.size(), 0);
    for (const auto& [key, at] : copy) g.copy[key.first] = at;
  }
}

// The tree cuts triangles and gives each piece its own three vertices with the normal of its
// plane; the normals and texture coordinates of the mesh are carried to the pieces by the
// barycentric coordinates of their corners in the triangle they come from.
void Raster::build_bsp(Mesh& g, const cg::Mesh& mesh, const std::vector<int>& faces) {
  g.bsp = std::make_unique<cg::VisibilityBsp>(mesh);
  const cg::Mesh& s = g.bsp->mesh();
  std::vector<Vertex> v;
  v.reserve(s.triangles.size() * 3);
  for (size_t t = 0; t < s.triangles.size(); ++t) {
    const uint32_t from = g.bsp->source()[t];
    const auto& src = mesh.triangles[from];
    const int material = from < faces.size() ? faces[from] : -1;
    const cg::Vec3 a = mesh.positions[src[0]], e0 = mesh.positions[src[1]] - a, e1 = mesh.positions[src[2]] - a;
    const double d00 = cg::dot(e0, e0), d01 = cg::dot(e0, e1), d11 = cg::dot(e1, e1), den = d00 * d11 - d01 * d01;
    for (uint32_t k : s.triangles[t]) {
      const cg::Vec3 p = s.positions[k], e2 = p - a;
      double wb = 0, wc = 0;
      if (den != 0) {
        wb = (d11 * cg::dot(e2, e0) - d01 * cg::dot(e2, e1)) / den;
        wc = (d00 * cg::dot(e2, e1) - d01 * cg::dot(e2, e0)) / den;
      }
      const double wa = 1 - wb - wc;
      cg::Vec3 n = s.normals[k];
      if (mesh.normals.size() == mesh.positions.size())
        n = cg::normalize(mesh.normals[src[0]] * wa + mesh.normals[src[1]] * wb + mesh.normals[src[2]] * wc);
      cg::Vec2 uv(0, 0);
      if (mesh.uvs.size() == mesh.positions.size())
        uv = mesh.uvs[src[0]] * wa + mesh.uvs[src[1]] * wb + mesh.uvs[src[2]] * wc;
      v.push_back(vertex(p, n, uv, material));
    }
  }
  g.bsp_vertices = gpu_.upload(v.data(), v.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
}

// The view and projection of the shadow map of the first light, which only has to see the objects
// that cast shadows: a point in shadow lies behind one of them, inside their cone. A directional
// light looks at them with an orthographic box around their sphere, and a point light with the
// narrowest frustum that holds the sphere, which fails when the light is inside it.
bool Raster::shadow_matrix(const Scene& scene, const Light& l, cg::Mat4& m, double& texel) const {
  const Bounds b = scene.bounds(true);
  if (b.empty()) return false;
  const cg::Vec3 c = b.center();
  const double r = std::max(b.radius(), 1e-3);
  auto up = [](cg::Vec3 d) { return std::fabs(cg::normalize(d).y) > 0.99 ? cg::Vec3(1, 0, 0) : cg::Vec3(0, 1, 0); };
  if (l.type == Light::Directional) {
    const cg::Vec3 d = cg::normalize(l.direction);
    m = vulkan(cg::orthographic(-r, r, -r, r, -0.5, -(2 * r + 1.5))) * cg::look_at(c - d * (r + 1), c, up(d));
    texel = 2 * r / kShadowSize;
    return true;
  }
  const double dist = cg::length(c - l.position);
  if (dist < 1.02 * r) return false;
  const double half = std::asin(r / dist) * 1.02;
  m = vulkan(cg::perspective_fov(2 * half, 1, -(dist - r) * 0.98, -(dist + r) * 1.02)) *
      cg::look_at(l.position, c, up(c - l.position));
  texel = 2 * dist * std::tan(half) / kShadowSize;
  return true;
}

void Raster::draw(VkCommandBuffer cb, const Scene& scene, const RasterSettings& r, const Highlight& highlight,
                  double exposure, double gamma, gpu::Image& color, gpu::Image& depth) {
  sync(scene);
  const double aspect = double(color.width) / color.height;
  const Orbit& o = scene.camera.orbit;
  const cg::Vec3 eye = o.eye(), forward = cg::normalize(o.target - eye);
  const bool ortho = scene.camera.projection == 1;
  const cg::Mat4 view = view_matrix(scene.camera);
  const cg::Mat4 proj = projection(scene.camera, aspect);
  const cg::Mat4 sky_matrix = cg::inverse(vulkan_projection(scene.camera.fovy, aspect, 0.02, 200) * view);

  // The frame goes through the command buffer, so a frame still in flight keeps the values it was
  // recorded with.
  GpuFrame f{};
  to_floats(view, f.view);
  to_floats(proj, f.proj);
  to_floats(sky_matrix, f.sky);
  set4(f.eye, eye, ortho ? 0 : 1);
  set4(f.forward, forward, 0);
  set4(f.ambient, linear(scene.ambient), 0);
  set4(f.background, linear(scene.background), 1);
  cg::Mat4 light;
  double texel = 0;
  const std::vector<Lit> lights = raster_lights(scene);
  const bool shadows = r.shadows && r.view == 0 && !lights.empty() && shadow_matrix(scene, lights[0].light, light, texel);
  to_floats(light, f.light);
  set4(f.shadow, {0, 1.5 * texel, double(r.shadow_filter)}, 1.0 / kShadowSize);
  // Nearest and farthest corner of the box of the objects that cast shadows, for the depth view; a
  // floor would stretch the range over its whole extent.
  const Bounds all = scene.bounds(!scene.bounds(true).empty());
  double dmin = 1e30, dmax = 0;
  for (int i = 0; i < 8 && !all.empty(); ++i) {
    cg::Vec3 p(i & 1 ? all.hi.x : all.lo.x, i & 2 ? all.hi.y : all.lo.y, i & 4 ? all.hi.z : all.lo.z);
    double d = ortho ? cg::dot(p - eye, forward) : cg::length(p - eye);
    dmin = std::min(dmin, d), dmax = std::max(dmax, d);
  }
  set4(f.depth, {std::max(dmin, 0.0), std::max(dmax, dmin + 1e-3), exposure}, gamma);
  set4(f.wire, linear(cg::Vec3(0.12, 0.13, 0.15)), 0.002);
  set4(f.edge, linear(cg::Vec3(0.02)), 0);
  set4(f.highlight, linear(cg::Vec3(1.0, 0.62, 0.15)), 0.45);
  f.modes[0] = r.interpolation;
  f.modes[1] = r.view;
  f.modes[2] = shadows ? 1 : 0;
  f.modes[3] = scene.environment;
  f.counts[0] = std::min<int>(kMaxLights, int(lights.size()));
  for (int i = 0; i < f.counts[0]; ++i) {
    const Light& l = lights[size_t(i)].light;
    if (l.type == Light::Directional)
      set4(f.lights[i].position, -cg::normalize(l.direction), 0);
    else
      set4(f.lights[i].position, l.position, 1);
    set4(f.lights[i].color, lights[size_t(i)].color, 0);
  }
  vkCmdUpdateBuffer(cb, frame_.buffer, 0, sizeof f, &f);
  gpu::barrier(cb);

  auto bind = [&](size_t i, int lines, const gpu::Buffer& vertices) {
    const Object& obj = scene.objects[i];
    Push p{};
    to_floats(obj.transform, p.model);
    const cg::Mat3 n = cg::normal_matrix(obj.transform);
    for (int c = 0; c < 3; ++c)
      for (int row = 0; row < 3; ++row) p.normal[c * 4 + row] = float(n(row, c));
    p.info[0] = obj.material, p.info[1] = lines;
    vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_ALL, 0, sizeof p, &p);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vertices.buffer, &offset);
  };
  auto draw_indexed = [&](const gpu::Buffer& indices, uint32_t count) {
    vkCmdBindIndexBuffer(cb, indices.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cb, count, 1, 0, 0, 0);
  };
  auto viewport = [&](uint32_t w, uint32_t h) {
    VkViewport vp{0, 0, float(w), float(h), 0, 1};
    VkRect2D sc{{0, 0}, {w, h}};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
  };
  // The projection flips y and so does the framebuffer of Vulkan, so the counterclockwise faces of
  // the meshes stay counterclockwise on the screen.
  auto state = [&](VkCullModeFlags cull, bool test, bool write, VkCompareOp op) {
    vkCmdSetCullMode(cb, cull);
    vkCmdSetFrontFace(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetDepthTestEnable(cb, test);
    vkCmdSetDepthWriteEnable(cb, write);
    vkCmdSetDepthCompareOp(cb, op);
  };
  auto drawn = [&](size_t i) { return scene.objects[i].visible && meshes_[i].count > 0; };

  if (shadows) {
    gpu::transition(cb, shadow_map_, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo sa{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    sa.imageView = shadow_map_.view;
    sa.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    sa.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    sa.clearValue.depthStencil = {0, 0};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {kShadowSize, kShadowSize}};
    ri.layerCount = 1;
    ri.pDepthAttachment = &sa;
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_);
    gpu::Writes().buffer(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frame_).push(gpu_, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_);
    viewport(kShadowSize, kShadowSize);
    vkCmdSetLineWidth(cb, 1);
    state(VK_CULL_MODE_NONE, true, true, VK_COMPARE_OP_GREATER_OR_EQUAL);
    for (size_t i = 0; i < scene.objects.size(); ++i) {
      if (!drawn(i) || !scene.objects[i].casts_shadow) continue;
      bind(i, 0, meshes_[i].vertices);
      draw_indexed(meshes_[i].indices, meshes_[i].count);
    }
    vkCmdEndRendering(cb);
    gpu::transition(cb, shadow_map_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }

  gpu::transition(cb, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  gpu::transition(cb, depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
  VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  ca.imageView = color.view;
  ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  const cg::Vec3 bg = linear(scene.background);
  ca.clearValue.color = {{float(bg.x), float(bg.y), float(bg.z), 1}};
  VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  da.imageView = depth.view;
  da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  da.clearValue.depthStencil = {0, 0};  // reversed depth, 0 is the far plane
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.renderArea = {{0, 0}, {color.width, color.height}};
  ri.layerCount = 1;
  ri.colorAttachmentCount = 1;
  ri.pColorAttachments = &ca;
  ri.pDepthAttachment = &da;
  vkCmdBeginRendering(cb, &ri);
  viewport(color.width, color.height);
  vkCmdSetLineWidth(cb, 1);
  gpu::Writes w;
  w.buffer(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frame_)
      .image(7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, shadow_map_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, shadow_sampler_);
  resources_.bind(w).push(gpu_, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_);

  if (scene.environment == 1 && r.view == 0) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, background_);
    state(VK_CULL_MODE_NONE, false, false, VK_COMPARE_OP_ALWAYS);
    vkCmdDraw(cb, 3, 1, 0, 0);
  }

  // Without the depth test the triangles still write their depth, so that the lines drawn after
  // them are hidden by whatever was drawn last.
  const VkCullModeFlags cull[3] = {VK_CULL_MODE_NONE, VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT};
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, r.polygons == 1 ? outline_ : fill_);
  state(cull[std::clamp(r.culling, 0, 2)], true, true, r.visibility == 0 ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_ALWAYS);
  std::vector<size_t> order(scene.objects.size());
  std::iota(order.begin(), order.end(), 0);
  auto object_eye = [&](size_t i) {
    return cg::transform_point(cg::inverse(scene.objects[i].transform), ortho ? eye - forward * 1e5 : eye);
  };
  if (r.visibility == 1) {
    // The painter's algorithm draws the objects from the one whose farthest corner is farthest
    // away, and the triangles of each in the back to front order of its BSP tree.
    std::vector<double> far_corner(scene.objects.size(), 0);
    for (size_t i = 0; i < scene.objects.size(); ++i)
      for (int k = 0; k < 8; ++k) {
        const Mesh& g = meshes_[i];
        cg::Vec3 p = cg::transform_point(scene.objects[i].transform,
                                         {k & 1 ? g.hi.x : g.lo.x, k & 2 ? g.hi.y : g.lo.y, k & 4 ? g.hi.z : g.lo.z});
        far_corner[i] = std::max(far_corner[i], ortho ? cg::dot(p - eye, forward) : cg::length(p - eye));
      }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return far_corner[a] > far_corner[b]; });
  }
  for (size_t i : order) {
    if (!drawn(i)) continue;
    Mesh& g = meshes_[i];
    if (r.visibility == 1) {
      if (!g.bsp) build_bsp(g, scene.objects[i].mesh, scene.objects[i].face_materials);
      std::vector<uint32_t> idx;
      for (uint32_t t : g.bsp->back_to_front(object_eye(i))) idx.insert(idx.end(), {3 * t, 3 * t + 1, 3 * t + 2});
      bind(i, 0, g.bsp_vertices);
      draw_indexed(write(g.order, idx.data(), idx.size() * sizeof(uint32_t)), uint32_t(idx.size()));
    } else {
      bind(i, 0, g.vertices);
      draw_indexed(g.indices, g.count);
    }
  }

  // Lines over the surfaces, tested against the depth they left: the wireframe of every triangle,
  // and the silhouettes and creases of cg::feature_edges, found again whenever the camera moves.
  if (r.overlay == 1 || r.overlay == 3) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, wire_);
    state(VK_CULL_MODE_NONE, true, false, VK_COMPARE_OP_GREATER_OR_EQUAL);
    for (size_t i = 0; i < scene.objects.size(); ++i) {
      if (!drawn(i)) continue;
      bind(i, 0, meshes_[i].vertices);
      draw_indexed(meshes_[i].indices, meshes_[i].count);
    }
  }
  if (r.overlay == 2 || r.overlay == 3) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, edges_);
    state(VK_CULL_MODE_NONE, true, false, VK_COMPARE_OP_GREATER_OR_EQUAL);
    vkCmdSetLineWidth(cb, float(std::clamp(color.height / 450.0, 1.0, 4.0)));
    for (size_t i = 0; i < scene.objects.size(); ++i) {
      if (!drawn(i)) continue;
      std::vector<uint32_t> lines = cg::feature_edges(meshes_[i].shared, object_eye(i), std::cos(r.crease));
      if (lines.empty()) continue;
      for (uint32_t& k : lines) k = meshes_[i].copy[k];
      bind(i, 1, meshes_[i].vertices);
      draw_indexed(write(meshes_[i].edges, lines.data(), lines.size() * sizeof(uint32_t)), uint32_t(lines.size()));
    }
  }
  const size_t h = size_t(highlight.object);
  if (highlight.object >= 0 && h < scene.objects.size() && drawn(h) && !highlight.triangles.empty()) {
    std::vector<uint32_t> idx;
    for (uint32_t t : highlight.triangles)
      if (3 * size_t(t) + 2 < meshes_[h].index.size())
        idx.insert(idx.end(), meshes_[h].index.begin() + 3 * t, meshes_[h].index.begin() + 3 * t + 3);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, select_);
    state(VK_CULL_MODE_NONE, true, false, VK_COMPARE_OP_GREATER_OR_EQUAL);
    bind(h, 2, meshes_[h].vertices);
    draw_indexed(write(highlight_, idx.data(), idx.size() * sizeof(uint32_t)), uint32_t(idx.size()));
  }
  vkCmdEndRendering(cb);
}

}  // namespace engine

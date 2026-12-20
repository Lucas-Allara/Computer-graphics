#include "tracer.h"

#include <algorithm>
#include <cmath>

#include "cg/transform.h"

namespace engine {

namespace {

const uint32_t kWhitted[] =
#include "whitted_comp.inc"
    ;
const uint32_t kPaths[] =
#include "path_comp.inc"
    ;

constexpr int kMaxLights = 8;

// The blocks of shaders/trace_common.glsl, in std140 and std430.
struct GpuLight {
  float position[4];
  float color[4];
};
struct GpuFrame {
  float eye[4], u[4], v[4], w[4], lens[4], display[4], ambient[4], background[4];
  int32_t modes[4], counts[4], path[4], emitting[4];
  GpuLight lights[kMaxLights];
};
struct GpuEmitter {
  float a[4], b[4], c[4], emission[4], power[4];
};
struct GpuInstance {
  float to_object[16], to_world[16], motion[4];
  int32_t info[4];
};
struct GpuNode {
  float lo[3];
  int32_t a;
  float hi[3];
  int32_t b;
};
struct GpuVertex {
  float position[4], normal[4];
};

void floats(const cg::Mat4& m, float out[16]) {
  for (int i = 0; i < 16; ++i) out[i] = float(m.m[size_t(i)]);
}

}  // namespace

const cg::Bvh& BvhCache::get(const Scene& scene, size_t object) {
  trees_.resize(scene.objects.size());
  versions_.resize(scene.objects.size(), -1);
  const Object& o = scene.objects[object];
  if (versions_[object] != o.version) trees_[object] = cg::Bvh(o.mesh), versions_[object] = o.version;
  return trees_[object];
}

Tracer::Tracer(gpu::Context& gpu, const Resources& resources) : gpu_(gpu), resources_(resources) {
  VkDevice dev = gpu_.device;
  const VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  set_ = gpu::push_set_layout(dev, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, storage, storage, sampled, sampled, sampled, sampled,
                                    storage, storage, storage, storage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storage});
  layout_ = gpu::pipeline_layout(dev, set_, 0);
  VkShaderModule m = gpu_.shader(kWhitted, sizeof(kWhitted));
  whitted_ = gpu::compute_pipeline(dev, m, layout_);
  vkDestroyShaderModule(dev, m, nullptr);
  m = gpu_.shader(kPaths, sizeof(kPaths));
  paths_ = gpu::compute_pipeline(dev, m, layout_);
  vkDestroyShaderModule(dev, m, nullptr);
  frame_ = gpu_.buffer(sizeof(GpuFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
}

Tracer::~Tracer() {
  VkDevice dev = gpu_.device;
  vkDeviceWaitIdle(dev);
  for (gpu::Buffer* b : {&frame_, &instances_, &nodes_, &triangles_, &vertices_, &emitters_}) gpu_.destroy(*b);
  gpu_.destroy(accumulation_);
  vkDestroyPipeline(dev, whitted_, nullptr);
  vkDestroyPipeline(dev, paths_, nullptr);
  vkDestroyPipelineLayout(dev, layout_, nullptr);
  vkDestroyDescriptorSetLayout(dev, set_, nullptr);
}

// Copies every mesh and its hierarchy into the buffers again when one of them changed. The nodes,
// triangles and vertices of all objects share three arrays, so the indices of each object are
// shifted by what the objects before it hold, and the triangles go in the order of the leaves.
void Tracer::sync(const Scene& scene, BvhCache& bvhs) {
  bool stale = versions_.size() != scene.objects.size();
  for (size_t i = 0; i < versions_.size() && i < scene.objects.size(); ++i) stale |= versions_[i] != scene.objects[i].version;
  if (!stale) return;
  vkDeviceWaitIdle(gpu_.device);
  std::vector<GpuNode> nodes;
  std::vector<int32_t> triangles;
  std::vector<GpuVertex> vertices;
  versions_.resize(scene.objects.size());
  roots_.assign(scene.objects.size(), -1);
  for (size_t i = 0; i < scene.objects.size(); ++i) {
    const Object& o = scene.objects[i];
    versions_[i] = o.version;
    const cg::Mesh& mesh = o.mesh;
    if (mesh.triangles.empty()) continue;
    const cg::Bvh& bvh = bvhs.get(scene, i);
    const int32_t node0 = int32_t(nodes.size()), tri0 = int32_t(triangles.size() / 4), vert0 = int32_t(vertices.size());
    roots_[i] = node0;
    for (size_t k = 0; k < mesh.positions.size(); ++k) {
      const cg::Vec3 p = mesh.positions[k];
      const cg::Vec3 n = k < mesh.normals.size() ? mesh.normals[k] : cg::Vec3(0.0);
      const cg::Vec2 uv = k < mesh.uvs.size() ? mesh.uvs[k] : cg::Vec2(0, 0);
      vertices.push_back({{float(p.x), float(p.y), float(p.z), float(uv.x)}, {float(n.x), float(n.y), float(n.z), float(uv.y)}});
    }
    for (uint32_t t : bvh.order()) {
      for (uint32_t v : mesh.triangles[t]) triangles.push_back(vert0 + int32_t(v));
      triangles.push_back(t < o.face_materials.size() ? o.face_materials[t] : -1);
    }
    for (const cg::Bvh::Node& n : bvh.nodes()) {
      GpuNode g{{float(n.box.lo.x), float(n.box.lo.y), float(n.box.lo.z)}, 0,
                {float(n.box.hi.x), float(n.box.hi.y), float(n.box.hi.z)}, 0};
      if (n.left < 0) {
        g.a = tri0 + n.first, g.b = n.count;
        if (n.count == 0) g.lo[0] = 1, g.hi[0] = -1, g.b = 1;  // an empty box that no ray enters
      } else {
        g.a = node0 + n.left, g.b = -1 - (node0 + n.right);
      }
      nodes.push_back(g);
    }
  }
  if (nodes.empty()) nodes.push_back(GpuNode{});
  if (triangles.empty()) triangles.assign(4, 0);
  if (vertices.empty()) vertices.push_back(GpuVertex{});
  for (gpu::Buffer* b : {&nodes_, &triangles_, &vertices_, &instances_}) gpu_.destroy(*b);
  const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  nodes_ = gpu_.upload(nodes.data(), nodes.size() * sizeof(GpuNode), usage);
  triangles_ = gpu_.upload(triangles.data(), triangles.size() * sizeof(int32_t), usage);
  vertices_ = gpu_.upload(vertices.data(), vertices.size() * sizeof(GpuVertex), usage);
  instances_ = gpu_.buffer(std::max<size_t>(1, scene.objects.size()) * sizeof(GpuInstance),
                           usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  samples_ = 0;
}

// The triangles in the world of every surface that emits, and the spheres that emit whole, each
// drawn with the share of the power of all of them that it gives, its area times the luminance of
// its radiance. The list is made again when an object or a material changes.
void Tracer::list_emitters(const Scene& scene) {
  std::vector<double> key;
  for (const Material& m : scene.materials) key.insert(key.end(), {m.emission.x, m.emission.y, m.emission.z, m.strength, m.exponent});
  for (const Object& o : scene.objects) {
    key.insert(key.end(), {double(o.version), double(o.visible), double(o.material)});
    key.insert(key.end(), o.transform.m.begin(), o.transform.m.end());
  }
  if (key == emitter_key_ && emitters_.buffer) return;
  emitter_key_ = key;
  auto radiance = [&](int material) { return linear(scene.materials[size_t(material)].emission) * scene.materials[size_t(material)].strength; };
  auto luminance = [](cg::Vec3 c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; };
  std::vector<GpuEmitter> list;
  std::vector<double> power;
  for (const Object& o : scene.objects) {
    if (!o.visible) continue;
    const double exponent = scene.materials[size_t(o.material)].exponent;
    const cg::Vec3 e = radiance(o.material);
    const bool round = std::fabs(o.scale.x - o.scale.y) < 1e-9 && std::fabs(o.scale.x - o.scale.z) < 1e-9;
    if (o.shape.kind == Shape::Sphere && o.face_materials.empty() && round) {
      if (luminance(e) <= 0) continue;
      GpuEmitter g{};
      set4(g.a, cg::transform_point(o.transform, cg::Vec3(0.0)), 1);
      set4(g.b, {std::fabs(o.scale.x), 0, 0}, 0);
      set4(g.emission, e, exponent);
      list.push_back(g);
      power.push_back(luminance(e) * 4 * cg::kPi * o.scale.x * o.scale.x);
      continue;
    }
    for (size_t t = 0; t < o.mesh.triangles.size(); ++t) {
      const int material = t < o.face_materials.size() && o.face_materials[t] >= 0 ? o.face_materials[t] : o.material;
      const cg::Vec3 r = radiance(material);
      if (luminance(r) <= 0) continue;
      cg::Vec3 p[3];
      for (int k = 0; k < 3; ++k) p[k] = cg::transform_point(o.transform, o.mesh.positions[o.mesh.triangles[t][size_t(k)]]);
      const double area = 0.5 * cg::length(cg::cross(p[1] - p[0], p[2] - p[0]));
      if (area <= 0) continue;
      GpuEmitter g{};
      set4(g.a, p[0], 0), set4(g.b, p[1], 0), set4(g.c, p[2], 0);
      set4(g.emission, r, scene.materials[size_t(material)].exponent);
      list.push_back(g);
      power.push_back(luminance(r) * area);
    }
  }
  double total = 0, sum = 0;
  for (double w : power) total += w;
  for (size_t i = 0; i < list.size(); ++i) {
    sum += power[i];
    list[i].power[0] = i + 1 == list.size() ? 1.0f : float(sum / total);
    list[i].power[1] = float(power[i] / total);
  }
  emitter_count_ = int(list.size());
  if (list.empty()) list.push_back(GpuEmitter{});
  vkDeviceWaitIdle(gpu_.device);
  gpu_.destroy(emitters_);
  emitters_ = gpu_.upload(list.data(), list.size() * sizeof(GpuEmitter), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

void Tracer::draw(VkCommandBuffer cb, Method method, const Scene& scene, const TraceSettings& t, BvhCache& bvhs,
                  double exposure, double gamma, gpu::Image& color) {
  sync(scene, bvhs);
  list_emitters(scene);
  if (accumulation_.width != color.width || accumulation_.height != color.height) {
    vkDeviceWaitIdle(gpu_.device);
    gpu_.destroy(accumulation_);
    accumulation_ = gpu_.image(color.width, color.height, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
    VkCommandBuffer once = gpu_.begin_once();
    gpu::transition(once, accumulation_, VK_IMAGE_LAYOUT_GENERAL);
    gpu_.end_once(once);
    samples_ = 0;
  }
  if (done(t)) return;

  // The objects that are drawn, with the motion of each over the shutter interval.
  std::vector<GpuInstance> instances;
  for (size_t i = 0; i < scene.objects.size(); ++i) {
    const Object& o = scene.objects[i];
    if (!o.visible || roots_[i] < 0) continue;
    GpuInstance g{};
    floats(cg::inverse(o.transform), g.to_object);
    floats(o.transform, g.to_world);
    set4(g.motion, o.motion, 0);
    g.info[0] = roots_[i], g.info[1] = o.material, g.info[2] = o.casts_shadow ? 1 : 0;
    instances.push_back(g);
  }

  const Camera& c = scene.camera;
  const cg::Vec3 eye = c.orbit.eye(), w = cg::normalize(eye - c.orbit.target);
  const cg::Vec3 u = cg::normalize(cg::cross(cg::Vec3(0, 1, 0), w)), v = cg::cross(w, u);
  const double half = std::tan(c.fovy / 2) * (c.projection == 1 ? c.orbit.distance : 1);
  GpuFrame f{};
  set4(f.eye, eye, c.projection == 1 ? 1 : 0);
  set4(f.u, u, half);
  set4(f.v, v, double(color.width) / color.height);
  set4(f.w, w, 0);
  set4(f.lens, {c.aperture, c.focus, 2 * std::tan(c.fovy / 2) / color.height}, std::max(t.cost, 1));
  set4(f.display, {exposure, gamma, 0}, 0);
  set4(f.ambient, linear(scene.ambient), 2e-4);
  set4(f.background, linear(scene.background), scene.environment);
  f.modes[0] = t.depth;
  f.modes[1] = (t.shadows ? 1 : 0) | (t.reflections ? 2 : 0) | (t.refractions ? 4 : 0);
  f.modes[2] = t.view;
  f.modes[3] = std::min<int>(kMaxLights, int(scene.lights.size()));
  f.counts[0] = int32_t(instances.size());
  f.counts[1] = samples_;
  f.counts[2] = std::max(1, t.samples);
  f.counts[3] = int32_t(color.width);
  f.path[0] = t.bounces, f.path[1] = t.sampling, f.path[2] = t.light_sampling ? 1 : 0, f.path[3] = t.spheres;
  f.emitting[0] = emitter_count_;
  for (int i = 0; i < f.modes[3]; ++i) {
    const Light& l = scene.lights[size_t(i)];
    if (l.type == Light::Directional)
      set4(f.lights[i].position, -cg::normalize(l.direction), 0);
    else
      set4(f.lights[i].position, l.position, 1);
    set4(f.lights[i].color, linear(l.color) * l.intensity, l.type == Light::Directional ? l.radius : l.size);
  }
  vkCmdUpdateBuffer(cb, frame_.buffer, 0, sizeof f, &f);
  if (!instances.empty()) vkCmdUpdateBuffer(cb, instances_.buffer, 0, instances.size() * sizeof(GpuInstance), instances.data());
  gpu::transition(cb, color, VK_IMAGE_LAYOUT_GENERAL);

  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, method == Paths ? paths_ : whitted_);
  gpu::Writes wr;
  wr.buffer(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frame_)
      .buffer(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, instances_)
      .buffer(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nodes_)
      .buffer(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, triangles_)
      .buffer(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vertices_)
      .image(11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, accumulation_.view, VK_IMAGE_LAYOUT_GENERAL)
      .image(12, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, color.view, VK_IMAGE_LAYOUT_GENERAL)
      .buffer(13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, emitters_);
  resources_.bind(wr).push(gpu_, cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_);
  vkCmdDispatch(cb, (color.width + 7) / 8, (color.height + 7) / 8, 1);
  gpu::barrier(cb);
  samples_ += f.counts[2];
}

}  // namespace engine

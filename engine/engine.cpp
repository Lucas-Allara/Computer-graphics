#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "imgui.h"
#include "imgui_impl_vulkan.h"

namespace engine {

namespace {

const uint32_t kDisplay[] =
#include "display_comp.inc"
    ;

struct DisplayPush {
  float exposure, gamma;
  int32_t curve;
};

}  // namespace

Engine::Engine(gpu::Context& gpu, const std::string& scene, bool with_ui) : gpu_(gpu), with_ui_(with_ui) {
  VkDevice dev = gpu_.device;
  display_set_ = gpu::push_set_layout(dev, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
  display_layout_ = gpu::pipeline_layout(dev, display_set_, sizeof(DisplayPush));
  VkShaderModule m = gpu_.shader(kDisplay, sizeof(kDisplay));
  display_pipeline_ = gpu::compute_pipeline(dev, m, display_layout_);
  vkDestroyShaderModule(dev, m, nullptr);
  resources_ = std::make_unique<Resources>(gpu_);
  raster_ = std::make_unique<Raster>(gpu_, *resources_);
  tracer_ = std::make_unique<Tracer>(gpu_, *resources_);
  std::vector<std::string> names = scene_names();
  auto it = std::find(names.begin(), names.end(), scene);
  scene_index_ = it == names.end() ? 0 : int(it - names.begin());
  load(names[size_t(scene_index_)]);
  resize(16, 16);
}

Engine::~Engine() {
  VkDevice dev = gpu_.device;
  vkDeviceWaitIdle(dev);
  if (texture_) ImGui_ImplVulkan_RemoveTexture(texture_);
  gpu_.destroy(radiance_);
  gpu_.destroy(depth_);
  gpu_.destroy(display_);
  tracer_.reset();
  raster_.reset();
  resources_.reset();
  vkDestroyPipeline(dev, display_pipeline_, nullptr);
  vkDestroyPipelineLayout(dev, display_layout_, nullptr);
  vkDestroyDescriptorSetLayout(dev, display_set_, nullptr);
}

void Engine::load(const std::string& name) {
  scene_ = make_scene(name);
  selection_ = Selection();
  halfedge_.reset();
  halfedge_version_ = -1;
  changed();
}

void Engine::resize(int width, int height) {
  if (int(radiance_.width) == width && int(radiance_.height) == height) return;
  vkDeviceWaitIdle(gpu_.device);
  if (texture_) ImGui_ImplVulkan_RemoveTexture(texture_);
  texture_ = VK_NULL_HANDLE;
  gpu_.destroy(radiance_);
  gpu_.destroy(depth_);
  gpu_.destroy(display_);
  const uint32_t w = uint32_t(std::max(1, width)), h = uint32_t(std::max(1, height));
  radiance_ = gpu_.image(w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  depth_ = gpu_.image(w, h, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  display_ = gpu_.image(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  VkCommandBuffer cb = gpu_.begin_once();
  gpu::transition(cb, display_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  gpu_.end_once(cb);
  if (with_ui_) texture_ = ImGui_ImplVulkan_AddTexture(display_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  changed();
}

std::vector<Section> Engine::sections() {
  RasterSettings& r = raster_settings_;
  TraceSettings& t = trace_settings_;
  std::vector<Section> s;
  s.push_back({"scene", "", {choice("environment", scene_.environment, {"background color", "sky"}),
                             color("background", scene_.background), color("ambient", scene_.ambient),
                             choice("renderer", renderer_, {"raster", "ray tracer", "path tracer"})}});
  Section raster{"raster", "raster", {choice("interpolation", r.interpolation, {"flat", "Gouraud", "Phong"}),
                                      choice("visibility", r.visibility, {"depth buffer", "painter", "none"}),
                                      choice("culling", r.culling, {"none", "back faces", "front faces"}),
                                      choice("polygons", r.polygons, {"filled", "outlines"}),
                                      choice("lines", r.overlay, {"none", "wireframe", "silhouettes and creases", "both"}),
                                      angle("crease angle", r.crease, 5, 120),
                                      choice("view", r.view, {"shaded", "normals", "texture coordinates", "depth", "texture level"}),
                                      toggle("shadows", r.shadows), integer("shadow filter", r.shadow_filter, 0, 3)}};
  raster.shown = renderer_ == 0;
  s.push_back(raster);
  Section samples{"samples", "samples", {integer("per frame", t.samples, 1, 64), integer("limit", t.limit, 1, 65536)}};
  samples.shown = renderer_ > 0;
  s.push_back(samples);
  Section trace{"ray tracer", "trace", {integer("depth", t.depth, 0, 12), toggle("shadows", t.shadows),
                                        toggle("reflections", t.reflections), toggle("refractions", t.refractions),
                                        choice("view", t.view, {"shaded", "cost"}), integer("cost scale", t.cost, 10, 2000)}};
  trace.shown = renderer_ == 1;
  s.push_back(trace);
  Section paths{"path tracer", "path", {integer("bounces", t.bounces, 0, 32),
                                        choice("hemisphere", t.sampling, {"uniform", "cosine"}),
                                        toggle("light sampling", t.light_sampling),
                                        choice("sphere lights", t.spheres, {"area", "cone"})}};
  paths.shown = renderer_ == 2;
  s.push_back(paths);
  s.push_back({"textures", "textures", {choice("filter", resources_->filter, {"nearest", "bilinear", "trilinear", "anisotropic"}),
                                        choice("wrap", resources_->wrap, {"repeat", "clamp to edge", "mirrored repeat"})}});
  for (size_t i = 0; i < scene_.lights.size(); ++i) {
    Light& l = scene_.lights[i];
    s.push_back({"light " + std::to_string(i + 1), "light" + std::to_string(i + 1),
                 {choice("type", l.type, {"directional", "point"}), vector("position", l.position),
                  vector("direction", l.direction), color("color", l.color), number("intensity", l.intensity, 0, 5),
                  number("size", l.size, 0, 4), angle("angular radius", l.radius, 0, 15)},
                 "lights"});
  }
  std::vector<const char*> materials;
  for (const Material& m : scene_.materials) materials.push_back(m.name.c_str());
  for (size_t i = 0; i < scene_.objects.size(); ++i) {
    Object& o = scene_.objects[i];
    Section sec{o.name, o.name,
                {toggle("visible", o.visible), choice("material", o.material, materials), vector("position", o.position),
                 vector("rotation", o.rotation, 0.5f), vector("scale", o.scale), vector("motion", o.motion)},
                "objects"};
    for (Param p : shape_params(o.shape)) {
      p.geometry = true;
      sec.params.push_back(p);
    }
    sec.changed = [this, i](bool geometry) {
      Object& obj = scene_.objects[i];
      obj.place();
      if (geometry) {
        obj.rebuild();
        if (selection_.object == int(i)) selection_ = Selection();
      }
    };
    if (o.shape.kind == Shape::Revolution || o.shape.kind == Shape::Extrusion)
      sec.extra = [this, i] { return profile_editor(scene_.objects[i].shape); };
    s.push_back(sec);
  }
  if (selection_.object >= 0) {
    Section sel{"selection", "selection",
                {number("angle limit", selection_.angle, 0, 180, false, "%.0f deg"),
                 choice("material", selection_.material, materials)}};
    sel.changed = [this](bool) { grow(); };
    sel.extra = [this] { return selection_panel(); };
    s.push_back(sel);
  }
  for (Material& m : scene_.materials)
    s.push_back({m.name, m.name,
                 {choice("shading", m.shading, {"Lambert", "Phong", "Blinn-Phong", "toon", "cool to warm"}),
                  color("color", m.color), color("specular", m.specular),
                  number("shininess", m.shininess, 1, 1000, true, "%.0f"), integer("bands", m.bands, 2, 8),
                  choice("texture", m.texture, {"none", "checkerboard", "uv grid", "marble"}),
                  choice("mapping", m.mapping, {"mesh", "planar", "spherical", "cylindrical"}),
                  number("texture scale", m.scale, 0.1, 100, true), number("bump", m.bump, 0, 2),
                  number("mirror", m.mirror, 0, 1), number("gloss", m.gloss, 0, 1),
                  number("transparency", m.transparency, 0, 1), number("index of refraction", m.ior, 1, 3),
                  color("attenuation", m.attenuation), color("emission", m.emission),
                  number("strength", m.strength, 0, 100, false, "%.2f"), number("exponent", m.exponent, 1, 100, true, "%.1f"),
                  choice("BRDF", m.brdf, {"Lambert", "coupled", "Ashikhmin-Shirley"}), number("R0", m.r0, 0, 1),
                  color("Rs", m.rs), number("nu", m.nu, 1, 10000, true, "%.0f"), number("nv", m.nv, 1, 10000, true, "%.0f")},
                 "materials"});
  Orbit& o = scene_.camera.orbit;
  s.push_back({"camera", "", {vector("target", o.target), number("distance", o.distance, 0.2, 100, true),
                              angle("azimuth", o.azimuth, -180, 180), angle("elevation", o.elevation, -89, 89),
                              choice("projection", scene_.camera.projection, {"perspective", "orthographic"}),
                              angle("field of view", scene_.camera.fovy, 10, 100),
                              number("aperture", scene_.camera.aperture, 0, 1),
                              number("focus distance", scene_.camera.focus, 0.2, 50, true)}});
  Section output{"output", "", {number("exposure", output_.exposure, 0.1, 10, true), number("gamma", output_.gamma, 1, 3),
                                choice("tone curve", output_.curve, {"clamp", "1 - exp(-L)"})}};
  output.restart = false;
  s.push_back(output);
  return s;
}

void Engine::panel() {
  ImGui::SeparatorText("scene");
  std::vector<std::string> names = scene_names();
  std::vector<const char*> labels;
  for (const std::string& n : names) labels.push_back(n.c_str());
  if (ImGui::Combo("scene", &scene_index_, labels.data(), int(labels.size()))) load(names[size_t(scene_index_)]);
  std::string group;
  int id = 0;
  for (const Section& s : sections()) {
    if (!s.shown) continue;
    ImGui::PushID(id++);
    bool open = true;
    if (s.group.empty()) {
      if (s.title != "scene") ImGui::SeparatorText(s.title.c_str());
    } else {
      if (s.group != group) ImGui::SeparatorText(s.group.c_str());
      open = ImGui::TreeNode(s.title.c_str());
    }
    group = s.group;
    if (open) {
      bool changed = false, geometry = false;
      for (const Param& p : s.params)
        if (edit(p)) changed = true, geometry |= p.geometry;
      if (s.extra && s.extra()) changed = geometry = true;
      if (changed && s.changed) s.changed(geometry);
      if (changed) this->changed(s.restart);
      if (!s.group.empty()) ImGui::TreePop();
    }
    ImGui::PopID();
  }
}

void Engine::set(const std::string& assignment) {
  const size_t eq = assignment.find('=');
  const std::string name = assignment.substr(0, eq), value = eq == std::string::npos ? "" : assignment.substr(eq + 1);
  for (const Section& s : sections())
    for (const Param& p : s.params)
      if (param_name(s, p) == name) {
        if (!engine::assign(p, value)) throw std::runtime_error("cannot set " + name + " to '" + value + "'");
        if (s.changed) s.changed(p.geometry);
        changed(s.restart);
        return;
      }
  throw std::runtime_error("no parameter named " + name);
}

void Engine::input(const Viewport& v) {
  // With ctrl held the left button selects instead of orbiting.
  Viewport w = v;
  if (ImGui::GetIO().KeyCtrl) {
    if (v.pressed[0]) pick(v.mouse.x / std::max(v.size.x, 1.0f), v.mouse.y / std::max(v.size.y, 1.0f));
    w.drag[0] = ImVec2(0, 0);
  }
  if (scene_.camera.orbit.update(w, scene_.camera.fovy)) changed();
  resize(v.width, v.height);
}

void Engine::pick(double fx, double fy) {
  const double aspect = double(radiance_.width) / std::max(radiance_.height, 1u);
  const cg::Mat4 inv = cg::inverse(projection(scene_.camera, aspect) * view_matrix(scene_.camera));
  const double x = 2 * fx - 1, y = 2 * fy - 1;
  // Points on the near plane, depth 1, and halfway to the far one.
  const cg::Vec4 a = inv * cg::Vec4(x, y, 1, 1), b = inv * cg::Vec4(x, y, 0.5, 1);
  const cg::Vec3 p0 = a.xyz() / a.w, p1 = b.xyz() / b.w;
  double best = cg::kInfinity;
  int object = -1, triangle = -1;
  for (size_t i = 0; i < scene_.objects.size(); ++i) {
    const Object& o = scene_.objects[i];
    if (!o.visible || o.mesh.triangles.empty()) continue;
    // The ray in the coordinates of the object keeps its parameter, so the hits compare.
    const cg::Mat4 to_object = cg::inverse(o.transform);
    const cg::Ray r{cg::transform_point(to_object, p0), cg::transform_direction(to_object, p1 - p0)};
    cg::Bvh::Hit hit;
    if (bvhs_.get(scene_, i).intersect(r, 0, best, hit)) best = hit.t, object = int(i), triangle = int(hit.triangle);
  }
  selection_.object = object, selection_.seed = triangle;
  if (object >= 0) selection_.material = scene_.objects[size_t(object)].material;
  grow();
  changed(false);
}

void Engine::grow() {
  Selection& s = selection_;
  s.faces.clear();
  if (s.object < 0 || s.object >= int(scene_.objects.size())) return;
  const Object& o = scene_.objects[size_t(s.object)];
  if (halfedge_version_ != o.version) {
    // The half-edge structure needs the copies of a vertex along the seams merged, and the faces
    // turned the same way.
    halfedge_.reset();
    halfedge_version_ = o.version;
    cg::PolyMesh p = cg::weld(o.mesh);
    const int flipped = p.faces.size() == o.mesh.triangles.size() ? cg::orient_consistently(p.faces) : -2;
    if (flipped == -2)
      s.topology = "welding dropped faces";
    else if (flipped == -1)
      s.topology = "not orientable, or an edge has more than two faces";
    else
      try {
        halfedge_ = std::make_unique<cg::HalfedgeMesh>(cg::HalfedgeMesh::build(p));
        s.topology = cg::to_string(cg::analyze(*halfedge_));
        if (flipped > 0) s.topology += "\n" + std::to_string(flipped) + " faces turned to agree with their neighbors";
      } catch (const std::exception& e) {
        s.topology = e.what();
      }
  }
  if (halfedge_ && s.seed >= 0 && s.seed < int(halfedge_->faces().size())) s.faces = halfedge_->grow_region(s.seed, s.angle);
}

bool Engine::assign() {
  Selection& s = selection_;
  if (s.object < 0 || s.faces.empty()) return false;
  Object& o = scene_.objects[size_t(s.object)];
  o.face_materials.resize(o.mesh.triangles.size(), -1);
  for (int f : s.faces) o.face_materials[size_t(f)] = s.material;
  o.touch();
  changed();
  return true;
}

void Engine::deselect() {
  selection_ = Selection();
  changed(false);
}

bool Engine::selection_panel() {
  Selection& s = selection_;
  Object& o = scene_.objects[size_t(s.object)];
  ImGui::Text("%s, %zu of %zu faces", o.name.c_str(), s.faces.size(), o.mesh.triangles.size());
  bool changed = false;
  if (ImGui::Button("assign")) changed = assign();
  ImGui::SameLine();
  if (ImGui::Button("reset faces")) {
    o.face_materials.clear();
    o.touch();
    changed = true;
  }
  ImGui::SameLine();
  if (ImGui::Button("deselect")) {
    deselect();
    return false;
  }
  ImGui::TextUnformatted(s.topology.c_str());
  return changed;
}

void Engine::image(const Viewport& v) const {
  if (texture_)
    ImGui::GetWindowDrawList()->AddImage(ImTextureRef((ImTextureID)texture_), v.pos, ImVec2(v.pos.x + v.size.x, v.pos.y + v.size.y));
}

void Engine::record(VkCommandBuffer cb) {
  if (!busy()) return;
  resources_->update(cb, scene_);
  if (renderer_ > 0) {
    if (restart_) tracer_->restart();
    tracer_->draw(cb, renderer_ == 1 ? Tracer::Whitted : Tracer::Paths, scene_, trace_settings_, bvhs_, output_.exposure,
                  output_.gamma, radiance_);
  } else {
    Highlight h;
    h.object = selection_.object;
    for (int f : selection_.faces) h.triangles.push_back(uint32_t(f));
    raster_->draw(cb, scene_, raster_settings_, h, output_.exposure, output_.gamma, radiance_, depth_);
  }
  restart_ = false;
  gpu::transition(cb, radiance_, VK_IMAGE_LAYOUT_GENERAL);
  gpu::transition(cb, display_, VK_IMAGE_LAYOUT_GENERAL);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, display_pipeline_);
  gpu::Writes()
      .image(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, radiance_.view, VK_IMAGE_LAYOUT_GENERAL)
      .image(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, display_.view, VK_IMAGE_LAYOUT_GENERAL)
      .push(gpu_, cb, VK_PIPELINE_BIND_POINT_COMPUTE, display_layout_);
  DisplayPush p{float(output_.exposure), float(output_.gamma), output_.curve};
  vkCmdPushConstants(cb, display_layout_, VK_SHADER_STAGE_ALL, 0, sizeof p, &p);
  vkCmdDispatch(cb, (display_.width + 15) / 16, (display_.height + 15) / 16, 1);
  gpu::transition(cb, display_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  dirty_ = false;
}

std::string Engine::status() const {
  char s[200];
  if (renderer_ > 0)
    std::snprintf(s, sizeof s, "cg_engine  ·  %s  ·  %s, %d samples  ·  %u x %u", scene_.name.c_str(),
                  renderer_ == 1 ? "ray tracer" : "path tracer", tracer_->samples(), radiance_.width, radiance_.height);
  else
    std::snprintf(s, sizeof s, "cg_engine  ·  %s  ·  raster  ·  %u x %u", scene_.name.c_str(), radiance_.width, radiance_.height);
  return s;
}

}  // namespace engine

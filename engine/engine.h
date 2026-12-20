// The engine: a scene, the renderers that draw it and the panel that edits both. The raster draws
// every frame anew, and the ray tracer and the path tracer add samples until the image converges;
// all of them write linear radiance into one target, and a compute pass turns it into the image
// that the viewport shows or that --out writes.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "app.h"
#include "cg/halfedge.h"
#include "cg/raytrace.h"
#include "gpu.h"
#include "params.h"
#include "raster.h"
#include "resources.h"
#include "scene.h"
#include "tracer.h"

namespace engine {

struct Output {
  double exposure = 1, gamma = 2.2;
  int curve = 0;  // clamp, 1 - exp(-L)
};

// Faces of one object grown from the face under a ctrl+click, across edges whose faces turn by at
// most the angle, and the topology of that object.
struct Selection {
  int object = -1, seed = -1;
  double angle = 30;  // degrees
  int material = 0;   // that the faces take
  std::vector<int> faces;
  std::string topology;
};

class Engine {
 public:
  // with_ui registers the image with ImGui, for the window; without it only --out uses it.
  Engine(gpu::Context& gpu, const std::string& scene, bool with_ui);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  void panel();
  // NAME=VALUE for one of the parameters of the panel; throws when there is no such parameter or
  // the value does not parse.
  void set(const std::string& assignment);
  // The camera follows the mouse, and the targets the size of the viewport.
  void input(const Viewport& v);
  // Selects the region around the face under the point (fx, fy) of the image, in fractions of its
  // width and height from the top left corner, as a ctrl+click there does.
  void pick(double fx, double fy);
  // Gives the selected faces the material of the selection; false when nothing is selected.
  bool assign();
  void deselect();
  void image(const Viewport& v) const;
  void resize(int width, int height);
  // Renders again when something changed since the last image, or adds samples while the ray
  // tracer converges.
  void record(VkCommandBuffer cb);
  bool busy() const { return dirty_ || (renderer_ > 0 && !tracer_->done(trace_settings_)); }
  std::string status() const;
  gpu::Image& display() { return display_; }

 private:
  void load(const std::string& name);
  std::vector<Section> sections();
  // The region of the selection again, after the seed, the angle or the mesh changed.
  void grow();
  bool selection_panel();
  // Something changed, and with restart the samples of the tracer no longer hold.
  void changed(bool restart = true) { dirty_ = true, restart_ |= restart; }

  gpu::Context& gpu_;
  bool with_ui_;
  Scene scene_;
  int scene_index_ = 0;
  int renderer_ = 0;  // raster, ray tracer, path tracer
  RasterSettings raster_settings_;
  TraceSettings trace_settings_;
  Output output_;
  std::unique_ptr<Resources> resources_;
  std::unique_ptr<Raster> raster_;
  std::unique_ptr<Tracer> tracer_;
  BvhCache bvhs_;
  Selection selection_;
  std::unique_ptr<cg::HalfedgeMesh> halfedge_;  // of the selected object
  int halfedge_version_ = -1;

  gpu::Image radiance_, depth_, display_;
  VkDescriptorSet texture_ = VK_NULL_HANDLE;  // the display image for ImGui
  VkDescriptorSetLayout display_set_ = VK_NULL_HANDLE;
  VkPipelineLayout display_layout_ = VK_NULL_HANDLE;
  VkPipeline display_pipeline_ = VK_NULL_HANDLE;
  bool dirty_ = true, restart_ = true;
};

}  // namespace engine

// The ray tracer and the path tracer of the engine, compute shaders that trace the scene on the GPU
// and add the samples of every frame into one image until it converges. The objects keep their
// meshes in their own coordinates under the hierarchies of cg::Bvh, which the shaders walk after
// moving each ray into the coordinates of the object, and the surfaces that emit are listed apart,
// in the world, for sampling them as lights.
#pragma once

#include <vector>

#include "cg/raytrace.h"
#include "gpu.h"
#include "resources.h"
#include "scene.h"

namespace engine {

struct TraceSettings {
  int samples = 1;   // per pixel in each frame
  int limit = 1024;  // samples per pixel after which the image stays
  // Whitted
  int depth = 6;  // largest number of bounces
  bool shadows = true, reflections = true, refractions = true;
  int view = 0;    // shaded, cost of the hierarchy
  int cost = 200;  // tests of the reddest pixel of the cost view
  // Paths
  int bounces = 6;
  int sampling = 1;          // of the hemisphere: uniform, cosine
  bool light_sampling = true;  // of the emitters, at every bounce that is not specular
  int spheres = 1;           // points of spherical emitters: uniform over the area, in the cone they subtend
};

// The hierarchies of the objects, in their own coordinates, built again when the version of an
// object changes. Picking uses them as well.
class BvhCache {
 public:
  // The object must have triangles.
  const cg::Bvh& get(const Scene& scene, size_t object);

 private:
  std::vector<cg::Bvh> trees_;
  std::vector<int> versions_;
};

class Tracer {
 public:
  Tracer(gpu::Context& gpu, const Resources& resources);
  ~Tracer();
  Tracer(const Tracer&) = delete;
  Tracer& operator=(const Tracer&) = delete;

  // Drops the samples so far, after the scene, the camera or the settings changed.
  void restart() { samples_ = 0; }
  enum Method { Whitted, Paths };
  // Adds the samples of one frame and writes the mean into color. exposure and gamma are those of
  // the display, which the cost view undoes.
  void draw(VkCommandBuffer cb, Method method, const Scene& scene, const TraceSettings& t, BvhCache& bvhs,
            double exposure, double gamma, gpu::Image& color);
  int samples() const { return samples_; }
  bool done(const TraceSettings& t) const { return samples_ >= t.limit; }

 private:
  void sync(const Scene& scene, BvhCache& bvhs);
  void list_emitters(const Scene& scene);

  gpu::Context& gpu_;
  const Resources& resources_;
  VkDescriptorSetLayout set_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline whitted_ = VK_NULL_HANDLE, paths_ = VK_NULL_HANDLE;
  gpu::Buffer frame_, instances_, nodes_, triangles_, vertices_, emitters_;
  gpu::Image accumulation_;
  std::vector<int> versions_;  // of the objects whose meshes are in the buffers
  std::vector<int> roots_;     // node of the root of each object, -1 for an empty mesh
  std::vector<double> emitter_key_;  // what the list of emitters was made from
  int emitter_count_ = 0;
  int samples_ = 0;
};

}  // namespace engine

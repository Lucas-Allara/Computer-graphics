// What every renderer of the engine reads: the image textures and their samplers, the tables of
// the solid noise, the sky of the sun and the materials of the scene. They are the bindings 1 to 6
// of shaders/common.glsl.
#pragma once

#include "gpu.h"
#include "scene.h"

namespace engine {

class Resources {
 public:
  explicit Resources(gpu::Context& gpu);
  ~Resources();
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;

  // Makes the sky follow the sun and records the materials into cb, before a renderer draws.
  void update(VkCommandBuffer cb, const Scene& scene);
  gpu::Writes& bind(gpu::Writes& w) const;

  int filter = 2;  // of the image textures: nearest, bilinear, trilinear, anisotropic
  int wrap = 0;    // repeat, clamp to edge, mirrored repeat

 private:
  void sky(cg::Vec3 sun);

  gpu::Context& gpu_;
  VkSampler samplers_[4][3] = {};  // filter, wrap
  VkSampler normal_sampler_ = VK_NULL_HANDLE, sky_sampler_ = VK_NULL_HANDLE;
  gpu::Image checker_, grid_, normal_map_, sky_;
  cg::Vec3 sky_sun_;
  gpu::Buffer materials_, noise_;
};

// Samplers of the engine, with the comparison of reversed depth when compare is set.
VkSampler make_sampler(VkDevice dev, VkFilter filter, VkSamplerMipmapMode mip, float max_lod, VkSamplerAddressMode u,
                       VkSamplerAddressMode v, float anisotropy, bool compare);
void set4(float out[4], cg::Vec3 v, double w);

}  // namespace engine

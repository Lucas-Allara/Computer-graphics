#include "resources.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "cg/shading.h"
#include "cg/texture.h"

namespace engine {

namespace {

// The blocks of shaders/common.glsl, in std430.
struct GpuMaterial {
  float color[4];        // linear kd
  float specular[4];     // ks and the shininess
  int32_t kinds[4];      // model, texture, mapping, bands
  float params[4];       // texture scale, bump, mirror, gloss
  float optics[4];       // transparency, index of refraction, r0 of the coupled model, BRDF
  float attenuation[4];  // the share of light left after one unit inside
  float emission[4];     // linear radiance and the exponent of the pattern
  float rs[4];           // of Ashikhmin-Shirley
  float lobe[4];         // nu and nv of Ashikhmin-Shirley
};
struct GpuNoise {
  float gradients[256][4];
  int32_t permutation[256];
};

uint32_t mip_count(uint32_t w, uint32_t h) { return uint32_t(std::floor(std::log2(std::max(w, h)))) + 1; }

// Half floats for the sky, truncated; its values lie between 0.1 and 6, far from the limits.
uint16_t to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  const int exponent = int((x >> 23) & 0xff) - 127 + 15;
  if (exponent <= 0) return uint16_t(sign);
  if (exponent >= 31) return uint16_t(sign | 0x7c00);
  return uint16_t(sign | uint32_t(exponent) << 10 | (x & 0x7fffff) >> 13);
}

std::vector<uint8_t> rgba8(const cg::Image& img) {
  std::vector<uint8_t> out(img.pixels.size() * 4, 255);
  for (size_t i = 0; i < img.pixels.size(); ++i) {
    const cg::Vec3 c = img.pixels[i];
    out[4 * i] = uint8_t(std::clamp(c.x, 0.0, 1.0) * 255 + 0.5);
    out[4 * i + 1] = uint8_t(std::clamp(c.y, 0.0, 1.0) * 255 + 0.5);
    out[4 * i + 2] = uint8_t(std::clamp(c.z, 0.0, 1.0) * 255 + 0.5);
  }
  return out;
}

// Rounded tiles, eight to a side like the squares of the checkerboard, with grooves between them.
cg::Image tile_heights(int size) {
  cg::Image h(size, size);
  const int cell = size / 8;
  for (int y = 0; y < size; ++y)
    for (int x = 0; x < size; ++x) {
      double fx = (x % cell + 0.5) / cell, fy = (y % cell + 0.5) / cell;
      double e = std::min(std::min(fx, 1 - fx), std::min(fy, 1 - fy));
      double t = std::clamp(e / 0.12, 0.0, 1.0);
      h.at(x, y) = cg::Vec3(t * t * (3 - 2 * t));
    }
  return h;
}

}  // namespace

void set4(float out[4], cg::Vec3 v, double w) {
  out[0] = float(v.x), out[1] = float(v.y), out[2] = float(v.z), out[3] = float(w);
}

VkSampler make_sampler(VkDevice dev, VkFilter filter, VkSamplerMipmapMode mip, float max_lod, VkSamplerAddressMode u,
                       VkSamplerAddressMode v, float anisotropy, bool compare) {
  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = sci.minFilter = filter;
  sci.mipmapMode = mip;
  sci.addressModeU = u;
  sci.addressModeV = sci.addressModeW = v;
  sci.anisotropyEnable = anisotropy > 1;
  sci.maxAnisotropy = anisotropy;
  sci.compareEnable = compare;
  sci.compareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
  sci.maxLod = max_lod;
  VkSampler s;
  VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &s));
  return s;
}

Resources::Resources(gpu::Context& gpu) : gpu_(gpu) {
  VkDevice dev = gpu_.device;
  // The filters of cg::Sampler. Nearest and bilinear read only level 0, as the library does, so
  // that their aliasing shows; trilinear mixes two levels and anisotropic adds up to 16 lookups
  // along the footprint.
  const VkSamplerAddressMode wraps[3] = {VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                         VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
  const float aniso = std::min(16.0f, gpu_.properties.limits.maxSamplerAnisotropy);
  for (int w = 0; w < 3; ++w) {
    samplers_[0][w] = make_sampler(dev, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, 0, wraps[w], wraps[w], 1, false);
    samplers_[1][w] = make_sampler(dev, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, 0, wraps[w], wraps[w], 1, false);
    samplers_[2][w] = make_sampler(dev, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_LOD_CLAMP_NONE, wraps[w], wraps[w], 1, false);
    samplers_[3][w] = make_sampler(dev, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_LOD_CLAMP_NONE, wraps[w], wraps[w], aniso, false);
  }
  normal_sampler_ = make_sampler(dev, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_LOD_CLAMP_NONE, wraps[0], wraps[0], aniso, false);
  sky_sampler_ = make_sampler(dev, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_LOD_CLAMP_NONE, wraps[0], wraps[1], 1, false);

  // The procedural images hold display values, so they are stored as sRGB and read back linear;
  // the normal map holds vectors and is read as it is.
  const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  auto texture = [&](const cg::Image& img, VkFormat format) {
    gpu::Image t = gpu_.image(uint32_t(img.width), uint32_t(img.height), format, usage, mip_count(img.width, img.height));
    std::vector<uint8_t> px = rgba8(img);
    gpu_.upload(t, px.data(), px.size());
    return t;
  };
  checker_ = texture(cg::checkerboard(512, 8, cg::Vec3(1.0), cg::Vec3(0.35)), VK_FORMAT_R8G8B8A8_SRGB);
  grid_ = texture(cg::uv_grid(512, 8), VK_FORMAT_R8G8B8A8_SRGB);
  normal_map_ = texture(cg::height_to_normal_map(tile_heights(512), {0.01, 0.01}), VK_FORMAT_R8G8B8A8_UNORM);

  GpuNoise noise{};
  cg::SolidNoise solid;
  for (int i = 0; i < 256; ++i) {
    set4(noise.gradients[i], solid.gradients()[size_t(i)], 0);
    noise.permutation[i] = solid.permutation()[size_t(i)];
  }
  noise_ = gpu_.upload(&noise, sizeof noise, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

Resources::~Resources() {
  VkDevice dev = gpu_.device;
  vkDeviceWaitIdle(dev);
  for (gpu::Buffer* b : {&materials_, &noise_}) gpu_.destroy(*b);
  for (gpu::Image* i : {&checker_, &grid_, &normal_map_, &sky_}) gpu_.destroy(*i);
  for (auto& row : samplers_)
    for (VkSampler s : row) vkDestroySampler(dev, s, nullptr);
  for (VkSampler s : {normal_sampler_, sky_sampler_}) vkDestroySampler(dev, s, nullptr);
}

void Resources::sky(cg::Vec3 sun) {
  vkDeviceWaitIdle(gpu_.device);
  gpu_.destroy(sky_);
  const cg::Image env = cg::sky_environment(1024, 512, sun);
  std::vector<uint16_t> px(env.pixels.size() * 4, to_half(1));
  for (size_t i = 0; i < env.pixels.size(); ++i) {
    const cg::Vec3 c = env.pixels[i];
    px[4 * i] = to_half(float(c.x)), px[4 * i + 1] = to_half(float(c.y)), px[4 * i + 2] = to_half(float(c.z));
  }
  sky_ = gpu_.image(1024, 512, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mip_count(1024, 512));
  gpu_.upload(sky_, px.data(), px.size() * sizeof(uint16_t));
  sky_sun_ = sun;
}

void Resources::update(VkCommandBuffer cb, const Scene& scene) {
  if (scene.environment == 1 && (!sky_.image || cg::length(scene.sun() - sky_sun_) > 1e-9)) sky(scene.sun());
  const size_t bytes = std::max<size_t>(1, scene.materials.size()) * sizeof(GpuMaterial);
  if (materials_.size < bytes) {
    vkDeviceWaitIdle(gpu_.device);
    gpu_.destroy(materials_);
    materials_ = gpu_.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  }
  // Through the command buffer, so that a frame still in flight keeps the values it was recorded
  // with.
  std::vector<GpuMaterial> mats(scene.materials.size());
  for (size_t i = 0; i < mats.size(); ++i) {
    const Material& m = scene.materials[i];
    set4(mats[i].color, linear(m.color), 1);
    set4(mats[i].specular, m.specular, m.shininess);
    mats[i].kinds[0] = m.shading, mats[i].kinds[1] = m.texture, mats[i].kinds[2] = m.mapping, mats[i].kinds[3] = m.bands;
    set4(mats[i].params, {m.scale, m.bump, m.mirror}, m.gloss);
    set4(mats[i].optics, {m.transparency, m.ior, m.r0}, m.brdf);
    set4(mats[i].attenuation, m.attenuation, 0);
    set4(mats[i].emission, linear(m.emission) * m.strength, m.exponent);
    set4(mats[i].rs, m.rs, 0);
    set4(mats[i].lobe, {m.nu, m.nv, 0}, 0);
  }
  if (!mats.empty()) vkCmdUpdateBuffer(cb, materials_.buffer, 0, mats.size() * sizeof(GpuMaterial), mats.data());
  gpu::barrier(cb);
}

gpu::Writes& Resources::bind(gpu::Writes& w) const {
  const int f = std::clamp(filter, 0, 3), r = std::clamp(wrap, 0, 2);
  const VkImageLayout read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  const VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  return w.buffer(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, materials_)
      .buffer(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, noise_)
      .image(3, sampled, checker_.view, read, samplers_[f][r])
      .image(4, sampled, grid_.view, read, samplers_[f][r])
      .image(5, sampled, normal_map_.view, read, normal_sampler_)
      .image(6, sampled, sky_.image ? sky_.view : checker_.view, read, sky_sampler_);
}

}  // namespace engine

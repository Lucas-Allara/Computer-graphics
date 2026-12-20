// Vulkan for the engine. The context holds the instance, the device and one queue that does
// graphics, compute and transfer; buffers and images get their own allocation each, which is
// enough for the few hundred resources of a scene. Everything uses Vulkan 1.3 with dynamic
// rendering and synchronization2, and descriptors are pushed with VK_KHR_push_descriptor, so the
// renderers keep no descriptor sets.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

struct SDL_Window;

namespace gpu {

void check(VkResult r, const char* what);
#define VK_CHECK(x) ::gpu::check((x), #x)

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;  // host-visible buffers stay mapped
};

struct Image {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  uint32_t width = 0, height = 0, mips = 1, layers = 1;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

class Context {
 public:
  // With a window the queue must also present to its surface; without one the engine renders
  // offscreen. validation turns on the Khronos validation layer when it is installed.
  Context(SDL_Window* window, bool validation);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  VkInstance instance = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties properties{};
  VkDevice device = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  PFN_vkCmdPushDescriptorSetKHR push_descriptors = nullptr;

  Buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible);
  // A device-local buffer filled through a staging copy.
  Buffer upload(const void* data, VkDeviceSize size, VkBufferUsageFlags usage);
  void destroy(Buffer& b);
  Image image(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage, uint32_t mips = 1,
              uint32_t layers = 1, bool cube = false);
  void destroy(Image& img);
  // Copies tightly packed pixels into mip 0 of every layer, then fills the other mips by blits,
  // each half the size of the one before, and leaves the image ready for sampling.
  void upload(Image& img, const void* pixels, VkDeviceSize bytes);
  // Copies mip 0 of layer 0 into host memory, as tightly packed pixels.
  std::vector<uint8_t> download(Image& img, uint32_t bytes_per_pixel);
  VkShaderModule shader(const uint32_t* code, size_t bytes);
  VkCommandBuffer begin_once();
  void end_once(VkCommandBuffer cb);  // submits and waits
  uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) const;

 private:
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
};

// Moves every mip and layer of the image to a new layout. The barrier waits for all earlier
// commands and makes all their writes visible; the scenes are small enough that coarse barriers
// cost nothing measurable.
void transition(VkCommandBuffer cb, Image& img, VkImageLayout layout);
// A full barrier between earlier and later commands, for buffers written by a dispatch.
void barrier(VkCommandBuffer cb);

// The graphics pipelines draw with dynamic rendering, so they name the formats of their targets.
// Viewport, scissor, culling, the front face, the depth test and write and the line width are dynamic
// state.
struct GraphicsDesc {
  VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  uint32_t stride = 0;  // bytes per vertex; 0 for no vertex input
  std::vector<VkVertexInputAttributeDescription> attributes;
  VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPolygonMode polygon = VK_POLYGON_MODE_FILL;
  std::vector<VkFormat> colors;
  VkFormat depth = VK_FORMAT_UNDEFINED;
  bool blend = false;  // alpha blending on the first color target
  float depth_bias = 0;
};
VkPipeline graphics_pipeline(VkDevice device, const GraphicsDesc& d);
VkPipeline compute_pipeline(VkDevice device, VkShaderModule module, VkPipelineLayout layout);
// A layout with one pushed descriptor set of the given types, binding 0 upwards, visible to all
// stages, and push constants of the given size.
VkDescriptorSetLayout push_set_layout(VkDevice device, const std::vector<VkDescriptorType>& types);
VkPipelineLayout pipeline_layout(VkDevice device, VkDescriptorSetLayout set, uint32_t push_bytes);

// Pushed descriptor writes, collected binding by binding.
class Writes {
 public:
  Writes& buffer(uint32_t binding, VkDescriptorType type, const Buffer& b);
  Writes& image(uint32_t binding, VkDescriptorType type, VkImageView view, VkImageLayout layout,
                VkSampler sampler = VK_NULL_HANDLE);
  void push(const Context& gpu, VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout);

 private:
  std::vector<VkWriteDescriptorSet> writes_;
  std::vector<VkDescriptorBufferInfo> buffers_;
  std::vector<VkDescriptorImageInfo> images_;
};

}  // namespace gpu

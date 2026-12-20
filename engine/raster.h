// The real-time renderer of the engine, a Vulkan graphics pipeline that draws the meshes of the
// scene into a color target of linear radiance and a depth buffer. It shades with the models of
// the materials at the vertices or the pixels, samples image and solid textures, casts shadows from
// a shadow map, reflects a sky, and can draw lines over the surfaces and order the triangles by the
// painter's algorithm instead of the depth buffer.
#pragma once

#include <memory>
#include <vector>

#include "cg/spatial.h"
#include "gpu.h"
#include "resources.h"
#include "scene.h"

namespace engine {

struct RasterSettings {
  int interpolation = 2;  // flat, Gouraud, Phong
  int visibility = 0;     // depth buffer, painter's algorithm, none
  int culling = 1;        // none, back faces, front faces
  int polygons = 0;       // filled, outlines
  int overlay = 0;        // none, wireframe, silhouettes and creases, both
  double crease = cg::radians(45);  // angle between the normals of the faces of a crease
  int view = 0;           // shaded, normals, texture coordinates, depth, texture level
  bool shadows = true;    // from the first light
  int shadow_filter = 1;  // radius in texels of the square of lookups
};

// Faces of one object drawn over the image in a translucent color, the selected region.
struct Highlight {
  int object = -1;
  std::vector<uint32_t> triangles;
};

class Raster {
 public:
  Raster(gpu::Context& gpu, const Resources& resources);
  ~Raster();
  Raster(const Raster&) = delete;
  Raster& operator=(const Raster&) = delete;

  // Draws the scene from its camera; color and depth must have the same size. exposure and gamma
  // are those of the display, which the debug views undo.
  void draw(VkCommandBuffer cb, const Scene& scene, const RasterSettings& r, const Highlight& highlight,
            double exposure, double gamma, gpu::Image& color, gpu::Image& depth);

 private:
  // Host-visible buffers used in turn, so that the one being written is never read by a frame
  // still in flight.
  struct Ring {
    gpu::Buffer buffers[3];
    int next = 0;
  };
  struct Mesh {
    gpu::Buffer vertices, indices;
    uint32_t count = 0;
    std::vector<uint32_t> index;  // the index buffer, three per triangle of the object
    cg::Mesh shared;              // the triangles with one index per position, for feature_edges
    std::vector<uint32_t> copy;   // a vertex of the buffer at each position of the mesh
    cg::Vec3 lo, hi;  // box in object coordinates
    Ring edges;
    std::unique_ptr<cg::VisibilityBsp> bsp;  // built the first time the painter's algorithm runs
    gpu::Buffer bsp_vertices;
    Ring order;
    int version = -1;  // of the object it was uploaded from
  };
  void sync(const Scene& scene);
  void release(Mesh& m);
  void build_bsp(Mesh& m, const cg::Mesh& mesh, const std::vector<int>& faces);
  const gpu::Buffer& write(Ring& ring, const void* data, size_t bytes);
  void destroy(Ring& ring);
  bool shadow_matrix(const Scene& scene, const Light& l, cg::Mat4& m, double& texel) const;

  gpu::Context& gpu_;
  const Resources& resources_;
  VkDescriptorSetLayout set_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline fill_ = VK_NULL_HANDLE, outline_ = VK_NULL_HANDLE, shadow_ = VK_NULL_HANDLE,
             background_ = VK_NULL_HANDLE, wire_ = VK_NULL_HANDLE, edges_ = VK_NULL_HANDLE, select_ = VK_NULL_HANDLE;
  VkSampler shadow_sampler_ = VK_NULL_HANDLE;
  gpu::Image shadow_map_;
  gpu::Buffer frame_;
  std::vector<Mesh> meshes_;
  Ring highlight_;
};

// The projections of the library, with near at z = +1 and far at z = -1 in normalized device
// coordinates, turned into those of Vulkan: y down and z from 0 at the far plane to 1 at the near
// one, the reversed depth that spreads its precision evenly.
cg::Mat4 vulkan(const cg::Mat4& projection);
cg::Mat4 vulkan_projection(double fovy, double aspect, double near, double far);
// The view of the camera and its projection, perspective or orthographic, for an image of the given
// width / height.
cg::Mat4 view_matrix(const Camera& c);
cg::Mat4 projection(const Camera& c, double aspect);
// Column-major floats for GLSL.
void to_floats(const cg::Mat4& m, float out[16]);

}  // namespace engine

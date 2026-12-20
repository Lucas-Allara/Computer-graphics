// The window of the engine and its frame loop: SDL2 opens the window, Vulkan presents to it, and
// Dear ImGui draws the panel and the viewport through its Vulkan backend. Without a window the same
// loop draws into an image of the size given by --size, which is how --shot writes the window
// with no display.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cg/math.h"
#include "gpu.h"
#include "imgui.h"

struct SDL_Window;

namespace engine {

class App {
 public:
  // --size WxH sets the window, --ui-scale S scales the panel, --shot FILE writes the window once
  // the image stops converging and quits, and --validation turns on the Vulkan validation layer.
  // offscreen draws without a window, as --shot does.
  App(int argc, char** argv, bool offscreen);
  ~App();
  App(const App&) = delete;
  App& operator=(const App&) = delete;

  // Handles the events and starts a frame of ImGui; false once the window closes. While nothing
  // changes and busy is false it waits for an event, so an idle engine takes no CPU or GPU.
  bool frame(bool busy);
  // Records record(cb) to draw the scene, then the window of ImGui over it, and presents.
  void present(const std::function<void(VkCommandBuffer)>& record);
  gpu::Context& gpu() { return *gpu_; }
  void title(const std::string& text);
  bool offscreen() const { return window_ == nullptr; }

 private:
  void create_swapchain();
  void destroy_swapchain();
  void write_shot();

  SDL_Window* window_ = nullptr;
  std::unique_ptr<gpu::Context> gpu_;
  std::string title_, shot_;
  int width_ = 1600, height_ = 1000;
  bool running_ = true, busy_ = false, resized_ = false;
  int quiet_frames_ = 0, frames_ = 0;

  // The swapchain, or the single offscreen image that stands for it.
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_B8G8R8A8_UNORM;
  VkExtent2D extent_{};
  std::vector<gpu::Image> images_;
  std::vector<VkSemaphore> rendered_;  // one per image, signalled when its commands end
  struct Frame {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
  };
  static constexpr int kFrames = 2;
  Frame frames_in_flight_[kFrames];
  int current_ = 0;
};

// The panel on the left and the viewport on the right, the area where the scene is drawn and the
// mouse acts on it.
struct Viewport {
  ImVec2 pos, size;   // window coordinates
  int width, height;  // pixels of the framebuffer, the size to render at
  bool hovered;
  ImVec2 mouse;    // cursor relative to pos
  ImVec2 drag[3];  // motion of the cursor this frame with each button held after a press on the
                   // area, in the order left, right, middle
  bool pressed[3], released[3];
  bool held;    // some button is held after a press on the area
  float wheel;  // steps of the wheel over the area
};

void begin_panel(float width_in_fonts);
Viewport end_panel();
void end();

// Camera on a sphere around a target. A left drag orbits at 0.3 degrees per pixel, a right drag or
// the wheel moves it closer or farther, and a middle drag pans; update returns true when it moved.
struct Orbit {
  cg::Vec3 target{0, 0, 0};
  double distance = 4, azimuth = 1.0, elevation = 0.35;  // radians, azimuth from +x towards +z
  bool update(const Viewport& v, double fovy);
  cg::Vec3 eye() const;
  static Orbit looking(cg::Vec3 eye, cg::Vec3 target);
};

// A key pressed while no text field has the keyboard.
bool key(ImGuiKey k, bool repeat = false);

}  // namespace engine

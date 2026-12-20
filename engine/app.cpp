#include "app.h"

#include <SDL2/SDL.h>
#include <SDL2/SDL_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "cg/image.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_vulkan.h"

namespace engine {

namespace {

std::string option(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return "";
}

bool flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return true;
  return false;
}

}  // namespace

App::App(int argc, char** argv, bool offscreen) : shot_(option(argc, argv, "--shot")) {
  std::string size = option(argc, argv, "--size");
  if (!size.empty() && std::sscanf(size.c_str(), "%dx%d", &width_, &height_) != 2)
    throw std::runtime_error("--size takes WIDTHxHEIGHT, such as 1600x900");
  offscreen = offscreen || !shot_.empty();
  if (!offscreen) {
    SDL_SetHint(SDL_HINT_VIDEODRIVER, "wayland,x11");
    if (SDL_Init(SDL_INIT_VIDEO) != 0) throw std::runtime_error(std::string("SDL: ") + SDL_GetError());
    window_ = SDL_CreateWindow("cg_engine", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, width_, height_,
                               SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!window_) throw std::runtime_error(std::string("SDL: ") + SDL_GetError());
  }
  gpu_ = std::make_unique<gpu::Context>(window_, flag(argc, argv, "--validation"));
  VkDevice dev = gpu_->device;
  for (Frame& f : frames_in_flight_) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = gpu_->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &f.cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &f.fence));
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &f.acquired));
  }
  create_swapchain();

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  ImGui::StyleColorsDark();
  ImGuiStyle& style = ImGui::GetStyle();
  std::string s = option(argc, argv, "--ui-scale");
  float scale = s.empty() ? 1.0f : std::stof(s);
  style.FontSizeBase = 16.0f;
  style.FrameRounding = style.GrabRounding = 3.0f;
  style.ScaleAllSizes(scale);
  style.FontScaleDpi = scale;
  const char* fonts[] = {"/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                         "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"};
  for (const char* f : fonts)
    if (std::filesystem::exists(f) && io.Fonts->AddFontFromFileTTF(f)) break;
  if (window_) ImGui_ImplSDL2_InitForVulkan(window_);

  ImGui_ImplVulkan_InitInfo ii{};
  ii.ApiVersion = VK_API_VERSION_1_3;
  ii.Instance = gpu_->instance;
  ii.PhysicalDevice = gpu_->physical;
  ii.Device = dev;
  ii.QueueFamily = gpu_->family;
  ii.Queue = gpu_->queue;
  ii.DescriptorPoolSize = 64;
  ii.MinImageCount = 2;
  ii.ImageCount = uint32_t(std::max<size_t>(2, images_.size()));
  ii.UseDynamicRendering = true;
  ii.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  ii.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
  ii.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &format_;
  ImGui_ImplVulkan_Init(&ii);
}

App::~App() {
  vkDeviceWaitIdle(gpu_->device);
  ImGui_ImplVulkan_Shutdown();
  if (window_) ImGui_ImplSDL2_Shutdown();
  ImGui::DestroyContext();
  destroy_swapchain();
  for (Frame& f : frames_in_flight_) {
    vkDestroyFence(gpu_->device, f.fence, nullptr);
    vkDestroySemaphore(gpu_->device, f.acquired, nullptr);
  }
  gpu_.reset();
  if (window_) {
    SDL_DestroyWindow(window_);
    SDL_Quit();
  }
}

void App::create_swapchain() {
  VkDevice dev = gpu_->device;
  if (!window_) {
    extent_ = {uint32_t(width_), uint32_t(height_)};
    images_.push_back(gpu_->image(extent_.width, extent_.height, format_,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
  } else {
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_->physical, gpu_->surface, &caps));
    int w, h;
    SDL_Vulkan_GetDrawableSize(window_, &w, &h);
    extent_ = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent : VkExtent2D{uint32_t(w), uint32_t(h)};
    extent_.width = std::clamp(extent_.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent_.height = std::clamp(extent_.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_->physical, gpu_->surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_->physical, gpu_->surface, &n, formats.data());
    // A UNORM format, so that the colors of ImGui and the gamma of the display pass arrive as they
    // are written.
    VkSurfaceFormatKHR chosen = formats[0];
    for (const VkSurfaceFormatKHR& f : formats)
      if (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) {
        chosen = f;
        break;
      }
    format_ = chosen.format;
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = gpu_->surface;
    sci.minImageCount = std::max(caps.minImageCount, 3u);
    if (caps.maxImageCount) sci.minImageCount = std::min(sci.minImageCount, caps.maxImageCount);
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent_;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &sci, nullptr, &swapchain_));
    vkGetSwapchainImagesKHR(dev, swapchain_, &n, nullptr);
    std::vector<VkImage> raw(n);
    vkGetSwapchainImagesKHR(dev, swapchain_, &n, raw.data());
    for (VkImage im : raw) {
      gpu::Image img;
      img.image = im;
      img.format = format_;
      img.width = extent_.width, img.height = extent_.height;
      VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.image = im;
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vci.format = format_;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      VK_CHECK(vkCreateImageView(dev, &vci, nullptr, &img.view));
      images_.push_back(img);
    }
  }
  for (size_t i = 0; i < images_.size(); ++i) {
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore s;
    VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &s));
    rendered_.push_back(s);
  }
}

void App::destroy_swapchain() {
  VkDevice dev = gpu_->device;
  for (VkSemaphore s : rendered_) vkDestroySemaphore(dev, s, nullptr);
  rendered_.clear();
  if (window_) {
    for (gpu::Image& img : images_) vkDestroyImageView(dev, img.view, nullptr);
    if (swapchain_) vkDestroySwapchainKHR(dev, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
  } else {
    for (gpu::Image& img : images_) gpu_->destroy(img);
  }
  images_.clear();
}

bool App::frame(bool busy) {
  busy_ = busy;
  ImGuiIO& io = ImGui::GetIO();
  if (window_) {
    // ImGui needs a few frames after an event for hovering and the like to settle; after that an
    // idle engine sleeps until the next event, or half a second for the blinking text cursor.
    if (!busy && quiet_frames_ > 3) SDL_WaitEventTimeout(nullptr, 500);
    ++quiet_frames_;
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      quiet_frames_ = 0;
      ImGui_ImplSDL2_ProcessEvent(&e);
      if (e.type == SDL_QUIT) running_ = false;
      if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) resized_ = true;
    }
    if (!running_) return false;
    if (resized_) {
      vkDeviceWaitIdle(gpu_->device);
      destroy_swapchain();
      create_swapchain();
      resized_ = false;
    }
    ImGui_ImplSDL2_NewFrame();
  } else {
    if (!running_) return false;
    io.DisplaySize = ImVec2(float(width_), float(height_));
    io.DeltaTime = 1.0f / 60;
  }
  ImGui_ImplVulkan_NewFrame();
  ImGui::NewFrame();
  if (key(ImGuiKey_Escape) || key(ImGuiKey_Q)) running_ = false;
  return true;
}

void App::present(const std::function<void(VkCommandBuffer)>& record) {
  ImGui::Render();
  VkDevice dev = gpu_->device;
  Frame& f = frames_in_flight_[current_];
  VK_CHECK(vkWaitForFences(dev, 1, &f.fence, VK_TRUE, UINT64_MAX));
  uint32_t index = 0;
  if (window_) {
    VkResult r = vkAcquireNextImageKHR(dev, swapchain_, UINT64_MAX, f.acquired, VK_NULL_HANDLE, &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
      resized_ = true;
      return;
    }
    if (r != VK_SUBOPTIMAL_KHR) VK_CHECK(r);
  }
  VK_CHECK(vkResetFences(dev, 1, &f.fence));
  VK_CHECK(vkResetCommandBuffer(f.cb, 0));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(f.cb, &bi));
  record(f.cb);

  gpu::Image& target = images_[index];
  target.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  gpu::transition(f.cb, target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  color.imageView = target.view;
  color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.clearValue.color = {{0.118f, 0.118f, 0.118f, 1.0f}};
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.renderArea = {{0, 0}, extent_};
  ri.layerCount = 1;
  ri.colorAttachmentCount = 1;
  ri.pColorAttachments = &color;
  vkCmdBeginRendering(f.cb, &ri);
  ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), f.cb);
  vkCmdEndRendering(f.cb);
  gpu::transition(f.cb, target, window_ ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  VK_CHECK(vkEndCommandBuffer(f.cb));

  VkPipelineStageFlags wait = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &f.cb;
  if (window_) {
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &f.acquired;
    si.pWaitDstStageMask = &wait;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rendered_[index];
  }
  VK_CHECK(vkQueueSubmit(gpu_->queue, 1, &si, f.fence));
  if (window_) {
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rendered_[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    VkResult r = vkQueuePresentKHR(gpu_->queue, &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
      resized_ = true;
    else
      VK_CHECK(r);
  }
  current_ = (current_ + 1) % kFrames;
  // The shot waits a few frames for the layout and for the end of an image that converges.
  if (!shot_.empty() && ++frames_ >= 4 && !busy_) write_shot();
}

void App::write_shot() {
  vkDeviceWaitIdle(gpu_->device);
  gpu::Image& img = images_[0];
  std::vector<uint8_t> bgra = gpu_->download(img, 4);
  cg::Image out(int(img.width), int(img.height));
  const bool bgr = format_ == VK_FORMAT_B8G8R8A8_UNORM;
  for (size_t i = 0; i < out.pixels.size(); ++i) {
    const uint8_t* p = &bgra[4 * i];
    out.pixels[i] = bgr ? cg::Vec3(p[2], p[1], p[0]) / 255.0 : cg::Vec3(p[0], p[1], p[2]) / 255.0;
  }
  cg::save_image(out, shot_);
  std::printf("wrote %s\n", shot_.c_str());
  running_ = false;
}

void App::title(const std::string& text) {
  if (text == title_) return;
  title_ = text;
  if (window_) SDL_SetWindowTitle(window_, text.c_str());
}

// ------------------------------------------------------------------------------- widgets

void begin_panel(float width_in_fonts) {
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->WorkPos);
  ImGui::SetNextWindowSize(vp->WorkSize);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  ImGui::Begin("##main", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                   ImGuiWindowFlags_NoBringToFrontOnFocus);
  ImGui::PopStyleVar(3);
  ImGui::BeginChild("##panel", ImVec2(width_in_fonts * ImGui::GetFontSize(), 0), ImGuiChildFlags_AlwaysUseWindowPadding);
  ImGui::PushItemWidth(-ImGui::GetFontSize() * 7.5f);  // room for the labels on the right
}

Viewport end_panel() {
  static bool held[3] = {false, false, false};
  ImGui::PopItemWidth();
  ImGui::EndChild();
  ImGui::SameLine(0, 0);
  ImGui::BeginChild("##view", ImVec2(0, 0), 0, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
  Viewport v{};
  v.pos = ImGui::GetCursorScreenPos();
  v.size = ImGui::GetContentRegionAvail();
  v.size.x = std::max(v.size.x, 1.0f);
  v.size.y = std::max(v.size.y, 1.0f);
  const float s = ImGui::GetIO().DisplayFramebufferScale.x;
  v.width = std::max(1, int(std::lround(v.size.x * s)));
  v.height = std::max(1, int(std::lround(v.size.y * s)));
  ImGui::InvisibleButton("##area", v.size,
                         ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
  ImGui::SetCursorScreenPos(v.pos);
  const ImGuiIO& io = ImGui::GetIO();
  v.hovered = ImGui::IsItemHovered();
  v.mouse = ImVec2(io.MousePos.x - v.pos.x, io.MousePos.y - v.pos.y);
  for (int b = 0; b < 3; ++b) {
    v.pressed[b] = v.hovered && ImGui::IsMouseClicked(b);
    if (v.pressed[b]) held[b] = true;
    v.released[b] = held[b] && !io.MouseDown[b];
    if (v.released[b]) held[b] = false;
    v.drag[b] = held[b] ? io.MouseDelta : ImVec2(0, 0);
    v.held |= held[b];
  }
  v.wheel = v.hovered ? io.MouseWheel : 0.0f;
  return v;
}

void end() {
  ImGui::EndChild();
  ImGui::End();
}

bool Orbit::update(const Viewport& v, double fovy) {
  const double k = 0.3 * cg::kPi / 180;  // radians per pixel
  const double limit = cg::radians(89);
  bool moved = false;
  if (v.drag[0].x != 0 || v.drag[0].y != 0) {
    azimuth = std::remainder(azimuth + v.drag[0].x * k, 2 * cg::kPi);
    elevation = std::clamp(elevation + v.drag[0].y * k, -limit, limit);
    moved = true;
  }
  if (v.drag[1].y != 0) {
    distance *= std::exp(0.005 * v.drag[1].y);
    moved = true;
  }
  if (v.wheel != 0) {
    distance *= std::pow(0.9, v.wheel);
    moved = true;
  }
  if (v.drag[2].x != 0 || v.drag[2].y != 0) {
    const cg::Vec3 forward = cg::normalize(target - eye());
    const cg::Vec3 right = cg::normalize(cg::cross(forward, {0, 1, 0})), up = cg::cross(right, forward);
    const double s = 2 * distance * std::tan(fovy / 2) / std::max(v.size.y, 1.0f);
    target = target - right * (v.drag[2].x * s) + up * (v.drag[2].y * s);
    moved = true;
  }
  return moved;
}

cg::Vec3 Orbit::eye() const {
  return target + cg::Vec3(std::cos(elevation) * std::cos(azimuth), std::sin(elevation), std::cos(elevation) * std::sin(azimuth)) * distance;
}

Orbit Orbit::looking(cg::Vec3 eye, cg::Vec3 target) {
  cg::Vec3 d = eye - target;
  double r = cg::length(d);
  return Orbit{target, r, std::atan2(d.z, d.x), std::asin(d.y / r)};
}

bool key(ImGuiKey k, bool repeat) { return !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(k, repeat); }

}  // namespace engine

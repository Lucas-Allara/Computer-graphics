// cg_engine, the rendering engine of the repository.
//
//   cg_engine [--scene NAME] [--set NAME=VALUE | --pick X,Y | --assign | --deselect]...
//             [--size WxH] [--ui-scale S] [--shot FILE] [--validation]
//   cg_engine --scene NAME [--set NAME=VALUE | --pick X,Y | --assign | --deselect]...
//             --out FILE [--size WxH]
//
// With a window the panel on the left edits the scene and the renderer and the scene is drawn on
// the right; a left drag orbits the camera, the right button and the wheel zoom and the middle
// button pans, ctrl and the left button select a region of faces, and Esc or Q quits. --set changes
// a parameter of the panel before the first frame, as in --set renderer=ray-tracer or
// --set Spot.texture=marble, --pick X,Y selects as a ctrl+click at the fractions X and Y of the
// width and height of the image, --assign gives the selected faces the material of the selection
// and --deselect clears it. --shot draws the same window without a display, once the tracer has
// converged, writes it to FILE and quits. --out renders only the scene, at the size of --size, and
// writes it to FILE.
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "app.h"
#include "cg/image.h"
#include "engine.h"

namespace {

std::string option(int argc, char** argv, const char* name, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return fallback;
}

// --set, --pick, --assign and --deselect in the order they are given.
void apply_settings(int argc, char** argv, engine::Engine& e) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--set") == 0 && i + 1 < argc) e.set(argv[++i]);
    if (std::strcmp(argv[i], "--pick") == 0 && i + 1 < argc) {
      double x, y;
      if (std::sscanf(argv[++i], "%lf,%lf", &x, &y) != 2) throw std::runtime_error("--pick takes X,Y");
      e.pick(x, y);
    }
    if (std::strcmp(argv[i], "--assign") == 0 && !e.assign()) throw std::runtime_error("--assign without a selection");
    if (std::strcmp(argv[i], "--deselect") == 0) e.deselect();
  }
}

bool flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return true;
  return false;
}

// The scene alone, without a window, after the ray tracer reached its sample limit.
void render_to_file(int argc, char** argv, const std::string& scene, const std::string& path) {
  int w = 1280, h = 720;
  std::string size = option(argc, argv, "--size", "1280x720");
  if (std::sscanf(size.c_str(), "%dx%d", &w, &h) != 2) throw std::runtime_error("--size takes WIDTHxHEIGHT");
  gpu::Context gpu(nullptr, flag(argc, argv, "--validation"));
  engine::Engine e(gpu, scene, false);
  e.resize(w, h);
  apply_settings(argc, argv, e);
  do {
    VkCommandBuffer cb = gpu.begin_once();
    e.record(cb);
    gpu.end_once(cb);
  } while (e.busy());
  std::vector<uint8_t> rgba = gpu.download(e.display(), 4);
  cg::Image img(w, h);
  for (size_t i = 0; i < img.pixels.size(); ++i)
    img.pixels[i] = cg::Vec3(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]) / 255.0;
  cg::save_image(img, path);
  std::printf("wrote %s\n", path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string scene = option(argc, argv, "--scene", "showcase");
    const std::string out = option(argc, argv, "--out", "");
    if (!out.empty()) {
      render_to_file(argc, argv, scene, out);
      return 0;
    }
    engine::App app(argc, argv, false);
    engine::Engine e(app.gpu(), scene, true);
    bool applied = false;
    while (app.frame(e.busy())) {
      engine::begin_panel(26);
      e.panel();
      engine::Viewport v = engine::end_panel();
      e.input(v);
      // After the first input, so that --pick sees the size of the viewport.
      if (!applied) apply_settings(argc, argv, e), applied = true;
      e.image(v);
      engine::end();
      app.title(e.status());
      app.present([&](VkCommandBuffer cb) { e.record(cb); });
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "cg_engine: %s\n", ex.what());
    return 1;
  }
  return 0;
}

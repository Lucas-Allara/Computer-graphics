#include "cg/image.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

namespace cg {

Image load_image(const std::string& path) {
  int w, h, n;
  unsigned char* data = stbi_load(path.c_str(), &w, &h, &n, 3);
  if (!data) throw std::runtime_error("cannot read image " + path);
  Image img(w, h);
  for (size_t i = 0; i < img.pixels.size(); ++i)
    img.pixels[i] = Vec3(data[3 * i], data[3 * i + 1], data[3 * i + 2]) / 255.0;
  stbi_image_free(data);
  return img;
}

void save_image(const Image& img, const std::string& path) {
  std::vector<unsigned char> bytes(img.pixels.size() * 3);
  for (size_t i = 0; i < img.pixels.size(); ++i)
    for (int c = 0; c < 3; ++c)
      bytes[3 * i + c] = static_cast<unsigned char>(std::lround(255.0 * clamp(img.pixels[i][c], 0, 1)));
  bool ok;
  std::string ext = path.size() >= 4 ? path.substr(path.size() - 4) : "";
  if (ext == ".ppm") {
    FILE* f = std::fopen(path.c_str(), "wb");
    ok = f != nullptr;
    if (ok) {
      std::fprintf(f, "P6\n%d %d\n255\n", img.width, img.height);
      ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
      std::fclose(f);
    }
  } else {
    ok = stbi_write_png(path.c_str(), img.width, img.height, 3, bytes.data(), img.width * 3) != 0;
  }
  if (!ok) throw std::runtime_error("cannot write image " + path);
}

double srgb_to_linear(double c) {
  return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

double linear_to_srgb(double c) {
  c = std::max(c, 0.0);
  return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

Image to_linear(const Image& img) {
  Image out = img;
  for (Vec3& p : out.pixels) p = {srgb_to_linear(p.x), srgb_to_linear(p.y), srgb_to_linear(p.z)};
  return out;
}

Image to_srgb(const Image& img) {
  Image out = img;
  for (Vec3& p : out.pixels) p = {linear_to_srgb(p.x), linear_to_srgb(p.y), linear_to_srgb(p.z)};
  return out;
}

Image to_grayscale(const Image& img) {
  Image out = img;
  for (Vec3& p : out.pixels) p = Vec3(0.299 * p.x + 0.587 * p.y + 0.114 * p.z);
  return out;
}

Image difference(const Image& a, const Image& b) {
  Image out(a.width, a.height);
  for (size_t i = 0; i < out.pixels.size(); ++i) out.pixels[i] = abs(a.pixels[i] - b.pixels[i]);
  return out;
}

double mean_squared_error(const Image& a, const Image& b) {
  if (a.width != b.width || a.height != b.height) throw std::invalid_argument("size mismatch");
  double s = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) {
    Vec3 d = a.pixels[i] - b.pixels[i];
    s += dot(d, d);
  }
  return s / (3.0 * a.pixels.size());
}

double psnr(const Image& a, const Image& b) {
  return 10.0 * std::log10(1.0 / mean_squared_error(a, b));
}

void blit(Image& dst, const Image& src, int x0, int y0) {
  for (int y = 0; y < src.height; ++y)
    for (int x = 0; x < src.width; ++x)
      if (dst.inside(x0 + x, y0 + y)) dst.at(x0 + x, y0 + y) = src.at(x, y);
}

Image hstack(const std::vector<Image>& images, int gap, Vec3 gap_color) {
  int w = 0, h = 0;
  for (const Image& im : images) {
    w += im.width;
    h = std::max(h, im.height);
  }
  w += gap * int(images.size() > 0 ? images.size() - 1 : 0);
  Image out(w, h, gap_color);
  int x = 0;
  for (const Image& im : images) {
    blit(out, im, x, 0);
    x += im.width + gap;
  }
  return out;
}

Image downsample(const Image& img, int k) {
  Image out(img.width / k, img.height / k);
  for (int y = 0; y < out.height; ++y)
    for (int x = 0; x < out.width; ++x) {
      Vec3 s;
      for (int j = 0; j < k; ++j)
        for (int i = 0; i < k; ++i) s += img.at(x * k + i, y * k + j);
      out.at(x, y) = s / double(k * k);
    }
  return out;
}

}  // namespace cg

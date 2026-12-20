// RGB images with one double per channel, loading and saving through stb, and error metrics.
#pragma once

#include <string>
#include <vector>

#include "cg/math.h"

namespace cg {

struct Image {
  int width = 0, height = 0;
  std::vector<Vec3> pixels;  // row-major, row 0 at the top

  Image() = default;
  Image(int w, int h, Vec3 fill = Vec3(0.0)) : width(w), height(h), pixels(size_t(w) * h, fill) {}
  Vec3& at(int x, int y) { return pixels[size_t(y) * width + x]; }
  const Vec3& at(int x, int y) const { return pixels[size_t(y) * width + x]; }
  bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
};

// 8-bit files map to [0, 1] without any change of transfer curve.
Image load_image(const std::string& path);
// Values are clamped to [0, 1] and rounded to 8 bits without gamma correction (FCG 3.2.2), so a
// caller that wants display values applies the transfer curve first, as tonemap does. The extension
// picks PNG or PPM.
void save_image(const Image& image, const std::string& path);

double srgb_to_linear(double c);
double linear_to_srgb(double c);
Image to_linear(const Image& image);
Image to_srgb(const Image& image);
// Luma with the weights of Rec. 601, copied to the three channels.
Image to_grayscale(const Image& image);
// |a - b| per channel.
Image difference(const Image& a, const Image& b);
double mean_squared_error(const Image& a, const Image& b);
// Peak signal-to-noise ratio in decibels for signals in [0, 1].
double psnr(const Image& a, const Image& b);
// Copies src into dst with its top left corner at (x, y), clipping what falls outside.
void blit(Image& dst, const Image& src, int x, int y);
// Places images side by side with a gap of the given color.
Image hstack(const std::vector<Image>& images, int gap = 0, Vec3 gap_color = Vec3(1.0));
// Box-filtered reduction by an integer factor, used for supersampling.
Image downsample(const Image& image, int factor);

}  // namespace cg

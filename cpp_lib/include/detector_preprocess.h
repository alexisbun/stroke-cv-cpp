#pragma once

#include "mediapipe/tasks/c/components/containers/landmark.h"
#include <algorithm>
#include <cstdint>
#include <libyuv.h>
#include <vector>

namespace detector_input {

constexpr int kSize = 256;

struct CropGeometry {
  int srcWidth = 0;
  int srcHeight = 0;
  int size = 0;
  int x = 0;
  int y = 0;
  bool valid() const { return size > 0; }
};

inline CropGeometry CenterSquare(int width, int height) {
  CropGeometry g;
  if (width < 2 || height < 2)
    return g;
  g.srcWidth = width;
  g.srcHeight = height;
  g.size = std::min(width, height) & ~1;
  g.x = ((width - g.size) / 2) & ~1;
  g.y = ((height - g.size) / 2) & ~1;
  return g;
}

struct YuvPlanes {
  const uint8_t *y = nullptr;
  const uint8_t *u = nullptr;
  const uint8_t *v = nullptr;
  int yStride = 0;
  int uStride = 0;
  int vStride = 0;
  int uvPixelStride = 1;
};

inline bool FromYuv(const YuvPlanes &p, const CropGeometry &g,
                    std::vector<uint8_t> &cropRgba, uint8_t *dstRgba) {
  if (!g.valid() || !p.y || !p.u || !p.v || !dstRgba)
    return false;
  const uint8_t *y = p.y + g.y * p.yStride + g.x;
  const uint8_t *u = p.u + (g.y / 2) * p.uStride + (g.x / 2) * p.uvPixelStride;
  const uint8_t *v = p.v + (g.y / 2) * p.vStride + (g.x / 2) * p.uvPixelStride;
  cropRgba.resize(static_cast<size_t>(g.size) * g.size * 4);
  if (libyuv::Android420ToABGR(y, p.yStride, u, p.uStride, v, p.vStride,
                               p.uvPixelStride, cropRgba.data(), g.size * 4,
                               g.size, g.size) != 0)
    return false;
  return libyuv::ARGBScale(cropRgba.data(), g.size * 4, g.size, g.size, dstRgba,
                           kSize * 4, kSize, kSize, libyuv::kFilterBox) == 0;
}

inline bool FromRgba(const uint8_t *rgba, int strideBytes, const CropGeometry &g,
                     uint8_t *dstRgba) {
  if (!g.valid() || !rgba || !dstRgba)
    return false;
  const uint8_t *src = rgba + g.y * strideBytes + g.x * 4;
  return libyuv::ARGBScale(src, strideBytes, g.size, g.size, dstRgba, kSize * 4,
                           kSize, kSize, libyuv::kFilterBox) == 0;
}

inline void ToFullFrame(MpNormalizedLandmark &lm, const CropGeometry &g) {
  const float w = static_cast<float>(g.srcWidth);
  const float h = static_cast<float>(g.srcHeight);
  const float s = static_cast<float>(g.size);
  lm.x = (lm.x * s + static_cast<float>(g.x)) / w;
  lm.y = (lm.y * s + static_cast<float>(g.y)) / h;
  lm.z = lm.z * s / w;
}

}

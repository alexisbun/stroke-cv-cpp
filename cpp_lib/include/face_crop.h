#pragma once

#include "face_mesh_triangles.h"
#include "mediapipe/tasks/c/components/containers/landmark.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// Utilities for computing the face ROI for ONNX inference
struct FaceROI {
  int x = 0;
  int y = 0;
  int size = 0;
};

inline FaceROI
ComputeFaceROI(const std::vector<MpNormalizedLandmark> &landmarks, int imgW,
               int imgH, int forcedSize = 0) {
  if (landmarks.empty() || imgW <= 0 || imgH <= 0)
    return FaceROI{};

  float minX = 1.0f;
  float maxX = 0.0f;
  float minY = 1.0f;
  float maxY = 0.0f;

  for (const auto &lm : landmarks) {
    minX = std::min(minX, lm.x);
    maxX = std::max(maxX, lm.x);
    minY = std::min(minY, lm.y);
    maxY = std::max(maxY, lm.y);
  }

  float faceW = (maxX - minX) * static_cast<float>(imgW);
  float faceH = (maxY - minY) * static_cast<float>(imgH);
  int calcSize = static_cast<int>(std::round(std::max(faceW, faceH) * 1.5f));
  calcSize = std::min({calcSize, imgW, imgH});

  int size = (forcedSize > 0) ? std::min({forcedSize, imgW, imgH}) : calcSize;

  float leftPupilX = 0.0f, leftPupilY = 0.0f;
  float rightPupilX = 0.0f, rightPupilY = 0.0f;

  if (landmarks.size() >= 478) {
    leftPupilX  = landmarks[468].x;
    leftPupilY  = landmarks[468].y;
    rightPupilX = landmarks[473].x;
    rightPupilY = landmarks[473].y;
  } else if (landmarks.size() >= 468) {
    leftPupilX  = (landmarks[33].x + landmarks[133].x) * 0.5f;
    leftPupilY  = (landmarks[33].y + landmarks[133].y) * 0.5f;
    rightPupilX = (landmarks[362].x + landmarks[263].x) * 0.5f;
    rightPupilY = (landmarks[362].y + landmarks[263].y) * 0.5f;
  } else {
    int centerX = static_cast<int>(std::round((minX + maxX) * 0.5f * imgW));
    int centerY = static_cast<int>(std::round((minY + maxY) * 0.5f * imgH));
    int x = std::clamp(centerX - size / 2, 0, imgW - size);
    int y = std::clamp(centerY - size / 2, 0, imgH - size);
    return FaceROI{x, y, size};
  }

  float glabellaX = landmarks[168].x;
  float glabellaY = landmarks[168].y;

  float pupilMidX = (leftPupilX + rightPupilX) * 0.5f;
  float pupilMidY = (leftPupilY + rightPupilY) * 0.5f;

  float cranialX = (pupilMidX + glabellaX) * 0.5f;
  float cranialY = (pupilMidY + glabellaY) * 0.5f;

  int cropTop  = static_cast<int>(std::round(cranialY * static_cast<float>(imgH) - 0.38f * static_cast<float>(size)));
  int cropLeft = static_cast<int>(std::round(cranialX * static_cast<float>(imgW) - 0.50f * static_cast<float>(size)));

  int x = std::clamp(cropLeft, 0, imgW - size);
  int y = std::clamp(cropTop,  0, imgH - size);

  return FaceROI{x, y, size};
}

inline void PlanarToRBB(const float *planarDelta, uint8_t *outRgb256) {
  constexpr int PIXELS = 256 * 256;
  const float *r = planarDelta;
  const float *g = planarDelta + PIXELS;
  const float *b = planarDelta + PIXELS * 2;
  auto encode = [](float d) {
    return static_cast<uint8_t>(std::clamp(std::round(d * 127.0f + 128.0f), 0.0f, 255.0f));
  };
  for (int i = 0; i < PIXELS; ++i) {
    outRgb256[i * 3 + 0] = encode(r[i]);
    outRgb256[i * 3 + 1] = encode(g[i]);
    outRgb256[i * 3 + 2] = encode(b[i]);
  }
}

inline void WarpCropTriangles(
    const uint8_t* srcCropRgb,
    const std::vector<MpNormalizedLandmark>& origLm,
    const std::vector<MpNormalizedLandmark>& strokeLm,
    const FaceROI& roi,
    int imgW, int imgH,
    uint8_t* dstWarpRgb)
{
    if (!srcCropRgb || !dstWarpRgb || origLm.size() < 478 || strokeLm.size() < 478 || roi.size <= 0) {
        if (srcCropRgb && dstWarpRgb) {
            std::memcpy(dstWarpRgb, srcCropRgb, 256 * 256 * 3);
        }
        return;
    }

    std::memcpy(dstWarpRgb, srcCropRgb, 256 * 256 * 3);

    struct Point2D { float x; float y; };
    std::vector<Point2D> origPts(478);
    std::vector<Point2D> strokePts(478);

    float invRoiSize = 255.0f / static_cast<float>(roi.size);
    for (size_t i = 0; i < 478; ++i) {
        origPts[i].x = (origLm[i].x * static_cast<float>(imgW) - static_cast<float>(roi.x)) * invRoiSize;
        origPts[i].y = (origLm[i].y * static_cast<float>(imgH) - static_cast<float>(roi.y)) * invRoiSize;

        strokePts[i].x = (strokeLm[i].x * static_cast<float>(imgW) - static_cast<float>(roi.x)) * invRoiSize;
        strokePts[i].y = (strokeLm[i].y * static_cast<float>(imgH) - static_cast<float>(roi.y)) * invRoiSize;
    }

    constexpr size_t numTriangles = NUM_FACE_INDICES / 3;
    for (size_t t = 0; t < numTriangles; ++t) {
        uint16_t i0 = FACE_MESH_TRIANGLES[t * 3 + 0];
        uint16_t i1 = FACE_MESH_TRIANGLES[t * 3 + 1];
        uint16_t i2 = FACE_MESH_TRIANGLES[t * 3 + 2];

        if (i0 >= 478 || i1 >= 478 || i2 >= 478) continue;

        const Point2D& p0 = strokePts[i0];
        const Point2D& p1 = strokePts[i1];
        const Point2D& p2 = strokePts[i2];

        const Point2D& q0 = origPts[i0];
        const Point2D& q1 = origPts[i1];
        const Point2D& q2 = origPts[i2];

        int minX = std::max(0, static_cast<int>(std::floor(std::min({p0.x, p1.x, p2.x}))));
        int maxX = std::min(255, static_cast<int>(std::ceil(std::max({p0.x, p1.x, p2.x}))));
        int minY = std::max(0, static_cast<int>(std::floor(std::min({p0.y, p1.y, p2.y}))));
        int maxY = std::min(255, static_cast<int>(std::ceil(std::max({p0.y, p1.y, p2.y}))));

        if (minX > maxX || minY > maxY) continue;

        float den = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y);
        if (std::abs(den) < 1e-5f) continue;
        float invDen = 1.0f / den;

        for (int y = minY; y <= maxY; ++y) {
            float py = static_cast<float>(y) + 0.5f;
            for (int x = minX; x <= maxX; ++x) {
                float px = static_cast<float>(x) + 0.5f;

                float l0 = ((p1.y - p2.y) * (px - p2.x) + (p2.x - p1.x) * (py - p2.y)) * invDen;
                float l1 = ((p2.y - p0.y) * (px - p2.x) + (p0.x - p2.x) * (py - p2.y)) * invDen;
                float l2 = 1.0f - l0 - l1;

                if (l0 >= -1e-3f && l1 >= -1e-3f && l2 >= -1e-3f) {
                    float sx = l0 * q0.x + l1 * q1.x + l2 * q2.x;
                    float sy = l0 * q0.y + l1 * q1.y + l2 * q2.y;

                    int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, 254);
                    int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, 254);
                    float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
                    float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);

                    float w00 = (1.0f - fx) * (1.0f - fy);
                    float w10 = fx * (1.0f - fy);
                    float w01 = (1.0f - fx) * fy;
                    float w11 = fx * fy;

                    int dstIdx = (y * 256 + x) * 3;
                    for (int c = 0; c < 3; ++c) {
                        float sampleVal = w00 * srcCropRgb[(y0 * 256 + x0) * 3 + c] +
                                          w10 * srcCropRgb[(y0 * 256 + (x0 + 1)) * 3 + c] +
                                          w01 * srcCropRgb[((y0 + 1) * 256 + x0) * 3 + c] +
                                          w11 * srcCropRgb[((y0 + 1) * 256 + (x0 + 1)) * 3 + c];
                        dstWarpRgb[dstIdx + c] = static_cast<uint8_t>(std::clamp(sampleVal, 0.0f, 255.0f));
                    }
                }
            }
        }
    }
}

inline constexpr int kStrokeRegion[] = {
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    36, 205, 206, 207, 187, 50, 101, 266, 425, 426, 427, 411, 280, 330, 92, 322, 165, 391,
    152, 148, 176, 149, 150, 136, 172, 58, 377, 400, 378, 379, 365, 397, 288, 361, 18, 200, 199, 175,
    2, 98, 327};

inline FaceROI ComputeStrokeROI(const std::vector<MpNormalizedLandmark> &landmarks, int imgW, int imgH) {
  if (landmarks.size() < 468 || imgW <= 0 || imgH <= 0)
    return FaceROI{};
  float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
  for (int idx : kStrokeRegion) {
    const float x = landmarks[idx].x * static_cast<float>(imgW);
    const float y = landmarks[idx].y * static_cast<float>(imgH);
    minX = std::min(minX, x); maxX = std::max(maxX, x);
    minY = std::min(minY, y); maxY = std::max(maxY, y);
  }
  int size = static_cast<int>(std::round(std::max(maxX - minX, maxY - minY) * 1.15f));
  size = std::min({size, imgW, imgH});
  if (size <= 0)
    return FaceROI{};
  const float cx = (minX + maxX) * 0.5f, cy = (minY + maxY) * 0.5f;
  const int x = std::clamp(static_cast<int>(std::round(cx - size * 0.5f)), 0, imgW - size);
  const int y = std::clamp(static_cast<int>(std::round(cy - size * 0.5f)), 0, imgH - size);
  return FaceROI{x, y, size};
}

inline void BlurPlanar256(float *planar, float sigma) {
  if (sigma <= 0.0f)
    return;
  constexpr int N = 256;
  const int radius = std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
  std::vector<float> kernel(2 * radius + 1);
  float sum = 0.0f;
  for (int i = -radius; i <= radius; ++i) {
    kernel[i + radius] = std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma));
    sum += kernel[i + radius];
  }
  for (float &k : kernel) k /= sum;
  std::vector<float> tmp(N * N);
  for (int c = 0; c < 3; ++c) {
    float *img = planar + c * N * N;
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        float acc = 0.0f;
        for (int k = -radius; k <= radius; ++k)
          acc += kernel[k + radius] * img[y * N + std::clamp(x + k, 0, N - 1)];
        tmp[y * N + x] = acc;
      }
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        float acc = 0.0f;
        for (int k = -radius; k <= radius; ++k)
          acc += kernel[k + radius] * tmp[std::clamp(y + k, 0, N - 1) * N + x];
        img[y * N + x] = acc;
      }
  }
}

inline MpNormalizedLandmark SensorToUpright(const MpNormalizedLandmark &lm) {
  MpNormalizedLandmark out = lm;
  out.x = 1.0f - lm.y;
  out.y = 1.0f - lm.x;
  return out;
}

inline std::vector<MpNormalizedLandmark>
SensorToUpright(const std::vector<MpNormalizedLandmark> &landmarks) {
  std::vector<MpNormalizedLandmark> out(landmarks.size());
  for (size_t i = 0; i < landmarks.size(); ++i)
    out[i] = SensorToUpright(landmarks[i]);
  return out;
}

inline FaceROI UprightRoiToSensor(const FaceROI &up, int sensorW, int sensorH) {
  return FaceROI{sensorW - up.y - up.size, sensorH - up.x - up.size, up.size};
}

inline FaceROI SensorRoiToUpright(const FaceROI &s, int sensorW, int sensorH) {
  return FaceROI{sensorH - s.y - s.size, sensorW - s.x - s.size, s.size};
}

inline FaceROI EvenAligned(const FaceROI &roi) {
  return FaceROI{roi.x & ~1, roi.y & ~1, roi.size & ~1};
}

inline void AntiTransposeRgb(const uint8_t *src, uint8_t *dst, int n) {
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      const uint8_t *s = src + ((n - 1 - c) * n + (n - 1 - r)) * 3;
      uint8_t *d = dst + (r * n + c) * 3;
      d[0] = s[0];
      d[1] = s[1];
      d[2] = s[2];
    }
  }
}

inline void DeltaTexCoords(const std::vector<MpNormalizedLandmark> &strokeSensor, const FaceROI &roiSensor,
                           int sensorW, int sensorH, std::vector<float> &uv) {
  uv.resize(strokeSensor.size() * 2);
  const float inv = 1.0f / static_cast<float>(roiSensor.size);
  for (size_t i = 0; i < strokeSensor.size(); ++i) {
    uv[i * 2 + 0] = (strokeSensor[i].x * static_cast<float>(sensorW) - static_cast<float>(roiSensor.x)) * inv;
    uv[i * 2 + 1] = (strokeSensor[i].y * static_cast<float>(sensorH) - static_cast<float>(roiSensor.y)) * inv;
  }
}

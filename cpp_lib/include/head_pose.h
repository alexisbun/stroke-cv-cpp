#pragma once

//

#include "face_mesh_triangles.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace head_pose {

constexpr int kVertices = 478;
constexpr int kStableCount = 24;
constexpr int kStable[kStableCount] = {10,  151, 9,  8,  168, 6,   197, 195, 109, 67,  103, 54,
                                       21,  338, 297, 332, 284, 251, 127, 356, 33,  263, 133, 362};
constexpr float kTemplate[kStableCount][3] = {
    {0.21f, -480.80f, 143.39f},    {0.21f, -392.85f, 125.13f},    {-0.14f, -296.75f, 112.22f},
    {0.18f, -248.48f, 121.62f},    {-0.31f, -204.16f, 125.50f},   {-0.54f, -161.10f, 101.82f},
    {0.07f, -121.52f, 74.22f},     {-0.32f, -85.51f, 43.83f},     {106.92f, -477.67f, 153.04f},
    {197.96f, -462.14f, 191.13f},  {280.84f, -429.23f, 255.71f},  {335.44f, -379.19f, 330.75f},
    {368.98f, -315.33f, 403.04f},  {-106.25f, -478.34f, 152.59f}, {-196.98f, -462.92f, 189.75f},
    {-280.20f, -430.69f, 253.98f}, {-334.64f, -380.98f, 328.73f}, {-367.95f, -317.31f, 400.80f},
    {393.45f, -161.59f, 542.34f},  {-392.58f, -163.64f, 539.16f}, {247.11f, -187.94f, 254.97f},
    {-248.47f, -188.93f, 253.49f}, {95.44f, -174.36f, 224.62f},   {-96.87f, -173.75f, 224.02f}};

using Mat3 = std::array<float, 9>;

struct Pose {
  Mat3 toFrontal{};
  float size = 0.0f;
  float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
};

inline std::array<float, 3> Apply(const Mat3 &R, float x, float y, float z) {
  return {R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z, R[6] * x + R[7] * y + R[8] * z};
}

inline Mat3 Transposed(const Mat3 &R) { return {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]}; }

inline std::array<double, 4> TopEigenvector(std::array<double, 16> A) {
  std::array<double, 16> V{};
  for (int i = 0; i < 4; ++i) V[i * 4 + i] = 1.0;
  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < 4; ++p)
      for (int q = p + 1; q < 4; ++q) off += A[p * 4 + q] * A[p * 4 + q];
    if (off < 1e-22) break;
    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        const double apq = A[p * 4 + q];
        if (std::abs(apq) < 1e-300) continue;
        const double theta = (A[q * 4 + q] - A[p * 4 + p]) / (2.0 * apq);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 4; ++k) {
          const double akp = A[k * 4 + p], akq = A[k * 4 + q];
          A[k * 4 + p] = c * akp - s * akq;
          A[k * 4 + q] = s * akp + c * akq;
        }
        for (int k = 0; k < 4; ++k) {
          const double apk = A[p * 4 + k], aqk = A[q * 4 + k];
          A[p * 4 + k] = c * apk - s * aqk;
          A[q * 4 + k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 4; ++k) {
          const double vkp = V[k * 4 + p], vkq = V[k * 4 + q];
          V[k * 4 + p] = c * vkp - s * vkq;
          V[k * 4 + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 4; ++i)
    if (A[i * 4 + i] > A[best * 4 + best]) best = i;
  return {V[0 * 4 + best], V[1 * 4 + best], V[2 * 4 + best], V[3 * 4 + best]};
}

inline Pose Estimate(const std::vector<float> &points) {
  double c[3] = {0, 0, 0}, t[3] = {0, 0, 0};
  for (int k = 0; k < kStableCount; ++k)
    for (int a = 0; a < 3; ++a) {
      c[a] += points[kStable[k] * 3 + a];
      t[a] += kTemplate[k][a];
    }
  for (int a = 0; a < 3; ++a) {
    c[a] /= kStableCount;
    t[a] /= kStableCount;
  }
  double S[3][3] = {};
  double sq = 0.0;
  for (int k = 0; k < kStableCount; ++k) {
    double p[3], q[3];
    for (int a = 0; a < 3; ++a) {
      p[a] = points[kStable[k] * 3 + a] - c[a];
      q[a] = kTemplate[k][a] - t[a];
      sq += p[a] * p[a];
    }
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[a][b] += p[a] * q[b];
  }
  const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2], Syx = S[1][0], Syy = S[1][1], Syz = S[1][2],
               Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
  const std::array<double, 16> N = {Sxx + Syy + Szz, Syz - Szy,       Szx - Sxz,        Sxy - Syx,
                                    Syz - Szy,       Sxx - Syy - Szz, Sxy + Syx,        Szx + Sxz,
                                    Szx - Sxz,       Sxy + Syx,       -Sxx + Syy - Szz, Syz + Szy,
                                    Sxy - Syx,       Szx + Sxz,       Syz + Szy,        -Sxx - Syy + Szz};
  const auto e = TopEigenvector(N);
  const double w = e[0], x = e[1], y = e[2], z = e[3];
  Pose pose;
  pose.toFrontal = {static_cast<float>(1 - 2 * (y * y + z * z)), static_cast<float>(2 * (x * y - w * z)),
                    static_cast<float>(2 * (x * z + w * y)),     static_cast<float>(2 * (x * y + w * z)),
                    static_cast<float>(1 - 2 * (x * x + z * z)), static_cast<float>(2 * (y * z - w * x)),
                    static_cast<float>(2 * (x * z - w * y)),     static_cast<float>(2 * (y * z + w * x)),
                    static_cast<float>(1 - 2 * (x * x + y * y))};
  pose.size = static_cast<float>(std::sqrt(sq / kStableCount));
  const Mat3 H = Transposed(pose.toFrontal);
  constexpr float kDeg = 57.29578f;
  pose.pitch = std::asin(std::clamp(H[7], -1.0f, 1.0f)) * kDeg;
  pose.yaw = std::atan2(-H[6], H[8]) * kDeg;
  pose.roll = std::atan2(-H[1], H[4]) * kDeg;
  return pose;
}

inline float MouthGap(const std::vector<float> &points, float size) {
  const float dx = points[13 * 3 + 0] - points[14 * 3 + 0];
  const float dy = points[13 * 3 + 1] - points[14 * 3 + 1];
  const float dz = points[13 * 3 + 2] - points[14 * 3 + 2];
  return std::sqrt(dx * dx + dy * dy + dz * dz) / std::max(size, 1e-6f);
}

inline float PoseFade(float yaw, float pitch) {
  const float t = std::clamp((std::max(std::abs(yaw), std::abs(pitch)) - 20.0f) / 20.0f, 0.0f, 1.0f);
  return 1.0f - t * t * (3.0f - 2.0f * t);
}

class FoldGuard {
public:
  void SetIgnoredTriangles(const std::vector<bool> &ignored) { ignored_ = ignored; }

  void Reset() {
    smoothed_.clear();
    step_ = 0;
    clearFrames_ = 0;
    upTarget_ = 0;
    shown_ = 1.0f;
  }

  float Update(const std::vector<float> &points, const std::vector<float> &disp, bool skipIgnored = true) {
    if (smoothed_.size() != points.size()) smoothed_ = points;
    for (size_t k = 0; k < points.size(); ++k) smoothed_[k] += kPointSmoothing * (points[k] - smoothed_[k]);
    Prepare(skipIgnored);
    while (step_ < kStepCount - 1 && MinAreaRatio(disp, kScales[step_]) < kFoldBelow) {
      ++step_;
      clearFrames_ = 0;
    }
    if (step_ > 0) {
      int best = -1;
      for (int j = 0; j < step_; ++j)
        if (MinAreaRatio(disp, kScales[j]) > kClearAbove) {
          best = j;
          break;
        }
      if (best >= 0) {
        upTarget_ = clearFrames_ == 0 ? best : std::max(upTarget_, best);
        if (++clearFrames_ >= kClearFrames) {
          step_ = upTarget_;
          clearFrames_ = 0;
        }
      } else {
        clearFrames_ = 0;
      }
    }
    const float target = kScales[step_];
    shown_ = target < shown_ ? std::max(target, shown_ - kRateDown) : std::min(target, shown_ + kRateUp);
    return shown_;
  }

private:
  static constexpr int kStepCount = 7;
  static constexpr float kScales[kStepCount] = {1.0f, 0.85f, 0.7f, 0.55f, 0.4f, 0.25f, 0.0f};
  static constexpr float kFoldBelow = -0.3f;
  static constexpr float kClearAbove = -0.15f;
  static constexpr int kClearFrames = 6;
  static constexpr float kPointSmoothing = 0.15f;
  static constexpr float kRateDown = 0.15f;
  static constexpr float kRateUp = 0.06f;

  static constexpr int kInnerLip[] = {78,  191, 80,  81, 82, 13, 312, 311, 310, 415,
                                      308, 324, 318, 402, 317, 14, 87,  178, 88,  95};

  std::vector<float> smoothed_;
  std::vector<float> area0_;
  std::vector<bool> checked_;
  std::vector<bool> ignored_;
  int step_ = 0;
  int clearFrames_ = 0;
  int upTarget_ = 0;
  float shown_ = 1.0f;

  float Area(size_t t, const std::vector<float> *disp, float s) const {
    const int a = FACE_MESH_TRIANGLES[t * 3], b = FACE_MESH_TRIANGLES[t * 3 + 1], c = FACE_MESH_TRIANGLES[t * 3 + 2];
    auto x = [&](int i) { return smoothed_[i * 3] + (disp ? s * (*disp)[i * 3] : 0.0f); };
    auto y = [&](int i) { return smoothed_[i * 3 + 1] + (disp ? s * (*disp)[i * 3 + 1] : 0.0f); };
    return (x(b) - x(a)) * (y(c) - y(a)) - (y(b) - y(a)) * (x(c) - x(a));
  }

  void Prepare(bool skipIgnored) {
    const size_t n = NUM_FACE_INDICES / 3;
    area0_.resize(n);
    std::vector<float> mag(n);
    for (size_t t = 0; t < n; ++t) {
      area0_[t] = Area(t, nullptr, 0.0f);
      mag[t] = std::abs(area0_[t]);
    }
    std::vector<float> sorted = mag;
    std::sort(sorted.begin(), sorted.end());
    const float pos = 0.1f * static_cast<float>(n - 1);
    const size_t lo = static_cast<size_t>(pos);
    const float cutoff = sorted[lo] + (pos - static_cast<float>(lo)) * (sorted[std::min(lo + 1, n - 1)] - sorted[lo]);
    auto onInnerLip = [](int v) { return std::find(std::begin(kInnerLip), std::end(kInnerLip), v) != std::end(kInnerLip); };
    checked_.resize(n);
    for (size_t t = 0; t < n; ++t) {
      const bool mouthOpening = onInnerLip(FACE_MESH_TRIANGLES[t * 3]) && onInnerLip(FACE_MESH_TRIANGLES[t * 3 + 1]) &&
                                onInnerLip(FACE_MESH_TRIANGLES[t * 3 + 2]);
      checked_[t] = mag[t] > cutoff && !mouthOpening && !(skipIgnored && t < ignored_.size() && ignored_[t]);
    }
  }

  float MinAreaRatio(const std::vector<float> &disp, float s) const {
    float worst = 1e9f;
    for (size_t t = 0; t < area0_.size(); ++t) {
      if (!checked_[t]) continue;
      worst = std::min(worst, Area(t, &disp, s) * (area0_[t] > 0.0f ? 1.0f : -1.0f) / std::abs(area0_[t]));
    }
    return worst;
  }
};

}

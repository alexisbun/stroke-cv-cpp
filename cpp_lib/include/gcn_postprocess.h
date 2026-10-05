#pragma once

#include "face_mesh_triangles.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace gcn_postprocess {

constexpr int kVertices = 478;
constexpr int kRelaxIterations = 20;
constexpr float kRelaxAlpha = 0.05f;
constexpr float kChinWeight = 0.05f;
constexpr float kDisplacementGain = 1.8f;

inline constexpr float kEyeFalloff[kVertices] = {
    1.000f, 0.948f, 1.000f, 0.078f, 0.715f, 0.309f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.998f, 0.997f, 0.000f, 0.000f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f, 0.000f, 0.000f, 0.000f,
    0.729f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.946f, 0.714f, 0.000f, 0.045f,
    0.882f, 0.747f, 0.688f, 0.338f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f, 1.000f, 0.976f,
    0.998f, 1.000f, 1.000f, 0.000f, 0.959f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f,
    1.000f, 1.000f, 1.000f, 0.993f, 1.000f, 1.000f, 1.000f, 0.934f, 1.000f, 1.000f, 1.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.732f, 1.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 0.155f, 0.330f, 0.862f, 0.000f, 0.000f, 0.000f, 1.000f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.799f, 0.033f, 0.027f, 0.081f, 0.057f,
    0.011f, 0.000f, 0.000f, 0.576f, 0.000f, 0.997f, 0.269f, 0.000f, 0.000f, 0.872f, 0.000f, 0.609f,
    1.000f, 0.000f, 0.436f, 1.000f, 1.000f, 0.673f, 1.000f, 0.000f, 1.000f, 1.000f, 0.494f, 0.000f,
    0.000f, 0.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.000f, 1.000f, 0.000f, 0.000f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f, 1.000f, 0.955f, 1.000f,
    0.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.000f, 0.013f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.000f, 0.000f, 0.000f, 1.000f,
    1.000f, 0.000f, 1.000f, 0.054f, 0.000f, 0.000f, 0.342f, 1.000f, 1.000f, 1.000f, 1.000f, 0.990f,
    1.000f, 0.976f, 1.000f, 1.000f, 1.000f, 0.511f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f,
    1.000f, 0.105f, 0.902f, 0.943f, 0.743f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.067f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.075f, 0.978f, 0.170f, 0.916f, 0.986f, 0.943f,
    0.998f, 0.993f, 1.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.077f, 0.000f, 0.998f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f, 0.000f,
    0.000f, 0.000f, 0.727f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.945f, 0.719f,
    0.000f, 0.045f, 0.880f, 0.746f, 0.675f, 0.332f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f,
    1.000f, 0.976f, 0.998f, 1.000f, 1.000f, 0.000f, 0.957f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f,
    0.000f, 0.000f, 1.000f, 1.000f, 1.000f, 0.991f, 1.000f, 1.000f, 1.000f, 0.932f, 1.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.724f,
    1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.148f, 0.323f, 0.859f, 0.000f, 0.000f, 0.000f, 1.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.800f, 0.026f, 0.023f, 0.076f,
    0.053f, 0.010f, 0.000f, 0.000f, 0.566f, 0.000f, 0.996f, 0.268f, 0.000f, 0.000f, 0.870f, 0.000f,
    0.608f, 1.000f, 0.000f, 0.436f, 1.000f, 1.000f, 0.655f, 1.000f, 0.000f, 1.000f, 1.000f, 0.490f,
    0.000f, 0.000f, 0.000f, 1.000f, 0.999f, 1.000f, 1.000f, 1.000f, 0.000f, 0.000f, 0.000f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 1.000f, 0.955f, 1.000f, 1.000f, 1.000f,
    1.000f, 1.000f, 0.000f, 0.013f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 0.000f, 0.000f, 0.000f, 1.000f, 1.000f, 0.000f, 1.000f, 0.000f,
    0.337f, 1.000f, 1.000f, 0.989f, 1.000f, 0.975f, 1.000f, 1.000f, 1.000f, 0.509f, 1.000f, 1.000f,
    1.000f, 1.000f, 1.000f, 1.000f, 1.000f, 0.102f, 0.900f, 0.944f, 0.741f, 0.000f, 0.000f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.059f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.067f, 0.977f,
    0.165f, 0.915f, 0.985f, 0.945f, 0.998f, 0.992f, 1.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f,
    0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f
};

inline constexpr int faceOvalIndicies[] = {
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58,  132, 93,  234, 127, 162, 21,  54,  103, 67,  109
    };
inline constexpr int upperFaceIndicies[] = {
        // Forehead 
        10, 151, 9, 8, 168, 6, 197, 195, 5,
        // Eyebrows
        70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
        300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
        // Eyes
        33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
        263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398,
        468, 469, 470, 471, 472, 473, 474, 475, 476, 477
    };
inline constexpr int chinIndicies[] = {
        18, 200, 199, 175,
        32, 208, 211, 210, 201, 204, 140, 171, 170, 169, 135, 138, 215, 177, 137, 227,
        262, 428, 431, 421, 424, 369, 396, 394, 395, 366, 401, 435, 367, 364
    };

inline constexpr int rightSmileLineLandmarks[] = {
    102, 48, 64, 165, 92, 186, 212, 57, 216, 61,
    36, 50, 101, 116, 117, 118, 119, 120, 121, 127,
    132, 137, 203, 205, 206, 207, 227, 93, 100, 142,
    148, 176, 149, 150, 136, 172
};

inline std::vector<float> BoundaryWeights() {
  std::vector<float> w(kVertices, 1.0f);
  for (int idx : faceOvalIndicies) w[idx] = 0.0f;
  for (int idx : upperFaceIndicies) w[idx] = 0.0f;
  for (int idx : chinIndicies) w[idx] = kChinWeight;
  return w;
}

inline std::vector<std::vector<int>> MeshNeighbors() {
  std::vector<std::vector<int>> nbrs(kVertices);
  auto add = [&nbrs](int u, int v) {
    if (std::find(nbrs[u].begin(), nbrs[u].end(), v) == nbrs[u].end()) nbrs[u].push_back(v);
  };
  for (size_t t = 0; t < NUM_FACE_INDICES / 3; ++t) {
    const int i0 = FACE_MESH_TRIANGLES[t * 3 + 0];
    const int i1 = FACE_MESH_TRIANGLES[t * 3 + 1];
    const int i2 = FACE_MESH_TRIANGLES[t * 3 + 2];
    if (i0 >= kVertices || i1 >= kVertices || i2 >= kVertices) continue;
    add(i0, i1); add(i0, i2); add(i1, i0); add(i1, i2); add(i2, i0); add(i2, i1);
  }
  return nbrs;
}

constexpr int kOutlineFadeRings = 3;

inline std::vector<float> OutlineFade(const std::vector<std::vector<int>> &nbrs) {
  std::vector<int> ring(kVertices, kOutlineFadeRings);
  std::vector<int> frontier;
  for (int v : faceOvalIndicies) {
    ring[v] = 0;
    frontier.push_back(v);
  }
  for (int r = 1; r < kOutlineFadeRings && !frontier.empty(); ++r) {
    std::vector<int> next;
    for (int v : frontier)
      for (int u : nbrs[v])
        if (ring[u] > r) {
          ring[u] = r;
          next.push_back(u);
        }
    frontier.swap(next);
  }
  std::vector<float> fade(kVertices);
  for (int i = 0; i < kVertices; ++i) fade[i] = static_cast<float>(ring[i]) / kOutlineFadeRings;
  return fade;
}

constexpr int kSmileLineFadeRings = 3;

inline std::vector<float> ComputeSmileLineWeights(const std::vector<std::vector<int>> &neighbors) {
  std::vector<int> ringDistance(kVertices, 999);
  std::vector<int> frontier;
  for (int landmarkIndex : rightSmileLineLandmarks) {
    ringDistance[landmarkIndex] = 0;
    frontier.push_back(landmarkIndex);
  }
  for (int r = 1; r <= kSmileLineFadeRings && !frontier.empty(); ++r) {
    std::vector<int> nextRing;
    for (int currentVertex : frontier) {
      for (int neighbor : neighbors[currentVertex]) {
        if (ringDistance[neighbor] > r) {
          ringDistance[neighbor] = r;
          nextRing.push_back(neighbor);
        }
      }
    }
    frontier.swap(nextRing);
  }
  std::vector<float> weights(kVertices, 0.0f);
  for (int i = 0; i < kVertices; ++i) {
    if (ringDistance[i] == 0) weights[i] = 1.0f;
    else if (ringDistance[i] == 1) weights[i] = 0.75f;
    else if (ringDistance[i] == 2) weights[i] = 0.45f;
    else if (ringDistance[i] == 3) weights[i] = 0.15f;
  }
  return weights;
}

inline void WeightAndRelax(std::vector<float> &dx, std::vector<float> &dy, std::vector<float> &dz,
                           const std::vector<float> &weights, const std::vector<std::vector<int>> &nbrs) {
  for (int i = 0; i < kVertices; ++i) {
    dx[i] *= weights[i] * kDisplacementGain;
    dy[i] *= weights[i] * kDisplacementGain;
    dz[i] *= weights[i] * kDisplacementGain;
  }
  for (int iter = 0; iter < kRelaxIterations; ++iter) {
    std::vector<float> nx = dx, ny = dy, nz = dz;
    for (int i = 0; i < kVertices; ++i) {
      if (weights[i] == 0.0f) {
        nx[i] = ny[i] = nz[i] = 0.0f;
        continue;
      }
      if (nbrs[i].empty()) continue;
      float sx = 0.0f, sy = 0.0f, sz = 0.0f;
      for (int n : nbrs[i]) {
        sx += dx[n];
        sy += dy[n];
        sz += dz[n];
      }
      const float inv = 1.0f / static_cast<float>(nbrs[i].size());
      nx[i] = (1.0f - kRelaxAlpha) * dx[i] + kRelaxAlpha * sx * inv;
      ny[i] = (1.0f - kRelaxAlpha) * dy[i] + kRelaxAlpha * sy * inv;
      nz[i] = (1.0f - kRelaxAlpha) * dz[i] + kRelaxAlpha * sz * inv;
    }
    dx.swap(nx);
    dy.swap(ny);
    dz.swap(nz);
  }
  const std::vector<float> outline = OutlineFade(nbrs);
  for (int i = 0; i < kVertices; ++i) {
    const float f = kEyeFalloff[i] * outline[i];
    dx[i] *= f;
    dy[i] *= f;
    dz[i] *= f;
  }
}

}

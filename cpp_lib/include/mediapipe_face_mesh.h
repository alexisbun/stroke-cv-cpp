#pragma once

#include "detector_preprocess.h"
#include "face_landmarker.h"
#include "face_crop.h"
#include "face_mesh_triangles.h"
#include "mediapipe/tasks/c/vision/core/image_processing_options.h"
#include <algorithm>
#include <android/hardware_buffer.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <libyuv.h>
#include <mutex>
#include <string>
#include <vector>

// forward declarations to mp structures (as opaque pointers)
struct MpFaceLandmarkerInternal;
typedef struct MpFaceLandmarkerInternal *MpFaceLandmarkerPtr;

struct MpImageInternal;
typedef struct MpImageInternal *MpImagePtr;

enum class FaceTrackingState : int {
  kInitializing = 0,
  kSearching = 1,
  kTracking = 2,
};

class FaceMesh {
public:
  FaceMesh();
  ~FaceMesh();

  bool InitializeFaceLandmarkerFromBuffer(const char *buffer, size_t size);
  void SetRotationDegrees(int degrees);
  void ProcessFrame(AHardwareBuffer *src_hardware_buffer, int64_t timestamp_ms);
  bool GetLatestLandmarks(std::vector<MpNormalizedLandmark> &out_landmarks);
  FaceTrackingState GetTrackingState() const { return state_.load(); }
  const std::string &GetLastError() const { return lastError_; };

private:
  std::mutex landmarkerMutex_;
  MpFaceLandmarkerPtr landmarker_ = nullptr;
  int64_t lastTimestampMs_ = -1;
  bool awaitingFirstFrame_ = true;
  std::string lastError_;
  std::atomic<int> rotationDegrees_{0};

  std::vector<uint8_t> cropBuffer_;
  std::vector<uint8_t> scaledBuffer_;
  bool loggedBufferInfo_ = false;

  std::mutex landmarksMutex_;
  std::vector<MpNormalizedLandmark> latestLandmarks_;
  detector_input::CropGeometry crop_;
  int64_t lastFaceMs_ = 0;
  int64_t searchStartMs_ = 0;

  std::atomic<FaceTrackingState> state_{FaceTrackingState::kInitializing};

  std::atomic<uint32_t> statFramesSent_{0};
  std::atomic<uint32_t> statFaces_{0};
  std::atomic<uint32_t> statEmpty_{0};
  std::atomic<uint32_t> statErrors_{0};
  double statPreprocessMs_ = 0.0;
  uint32_t statPreprocessCount_ = 0;
  int64_t statWindowStartMs_ = 0;

  static void onFaceLandmarksReady(MpStatus status,
                                   const MpFaceLandmarkerResult *result,
                                   MpImagePtr image, int64_t timestamp_ms);

  void handleResult(MpStatus status, const MpFaceLandmarkerResult *result);
  void logStats(int64_t nowMs);
};

inline bool CropAndResizeHardwareBuffer(AHardwareBuffer *buffer,
                                        const FaceROI &roi,
                                        uint8_t *dstRgb256) {
  if (!buffer || roi.size <= 0 || !dstRgb256)
    return false;

  AHardwareBuffer_Desc desc;
  AHardwareBuffer_describe(buffer, &desc);

  AHardwareBuffer_Planes planes;
  int status = AHardwareBuffer_lockPlanes(
      buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &planes);
  if (status != 0 || planes.planeCount < 3) {
    if (status == 0)
      AHardwareBuffer_unlock(buffer, nullptr);
    return false;
  }

  int rx = std::clamp(roi.x & ~1, 0, static_cast<int>(desc.width) - 2);
  int ry = std::clamp(roi.y & ~1, 0, static_cast<int>(desc.height) - 2);
  int rSize =
      std::clamp(roi.size & ~1, 2,
                 static_cast<int>(std::min(desc.width - rx, desc.height - ry)));

  const uint8_t *yPlane =
      reinterpret_cast<const uint8_t *>(planes.planes[0].data);
  const uint8_t *uPlane =
      reinterpret_cast<const uint8_t *>(planes.planes[1].data);
  const uint8_t *vPlane =
      reinterpret_cast<const uint8_t *>(planes.planes[2].data);

  int yStride = planes.planes[0].rowStride;
  int uStride = planes.planes[1].rowStride;
  int vStride = planes.planes[2].rowStride;
  int uvPixelStride = planes.planes[1].pixelStride;

  const uint8_t *cropY = yPlane + ry * yStride + rx;
  const uint8_t *cropU = uPlane + (ry / 2) * uStride + (rx / 2) * uvPixelStride;
  const uint8_t *cropV = vPlane + (ry / 2) * vStride + (rx / 2) * uvPixelStride;

  std::vector<uint8_t> cropRgba(rSize * rSize * 4);
  libyuv::Android420ToABGR(cropY, yStride, cropU, uStride, cropV, vStride,
                           uvPixelStride, cropRgba.data(), rSize * 4, rSize,
                           rSize);

  AHardwareBuffer_unlock(buffer, nullptr);

  std::vector<uint8_t> scaledRgba(256 * 256 * 4);
  libyuv::ARGBScale(cropRgba.data(), rSize * 4, rSize, rSize, scaledRgba.data(),
                    256 * 4, 256, 256, libyuv::kFilterBilinear);

  for (int i = 0; i < 256 * 256; ++i) {
    dstRgb256[i * 3 + 0] = scaledRgba[i * 4 + 0];
    dstRgb256[i * 3 + 1] = scaledRgba[i * 4 + 1];
    dstRgb256[i * 3 + 2] = scaledRgba[i * 4 + 2];
  }

  return true;
}

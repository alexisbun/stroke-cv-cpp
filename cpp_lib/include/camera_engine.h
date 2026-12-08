#pragma once
#include <android/native_window.h>
#include <media/NdkImage.h>
#include <media/NdkImageReader.h>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <atomic>
#include <array>
#include <chrono>

#include "egl_utils.h"
#include "image_reader_handler.h"
#include "stroke_model_inference.h"
#include "gcn_postprocess.h"

class NDKCamera;

class CameraEngine
{
public:
  explicit CameraEngine(ANativeWindow *window, int32_t width, int32_t height,
                        int32_t format);
  ~CameraEngine();

  ANativeWindow *GetWindow() const { return displayWindow_; }
  int32_t GetWidth() const { return width_; }
  int32_t GetHeight() const { return height_; }
  int32_t GetFormat() const { return format_; }

  double GetFps() const { return currentFps_; }

private:
  NDKCamera *ndkCamera_;
  EGLManager eglManager_;
  ImageReaderHandler readerHandler_;

  ANativeWindow *displayWindow_;
  int32_t width_;
  int32_t height_;
  int32_t format_;
  GLuint textureId_;

  std::thread renderThread_;
  std::mutex mutex_;
  std::condition_variable cv_;

  bool isRunning_;
  bool frameReady_;

  AImage *pendingImage_;
  AHardwareBuffer *pendingBuffer_;

  std::chrono::high_resolution_clock::time_point lastWriteTime_;
  double currentFps_ = 0;
  bool isFirstFrame_ = true;

  std::thread unetWorkerThread_;
  std::mutex unetMutex_;
  std::condition_variable unetCv_;
  bool unetRunning_ = false;
  bool unetRequestReady_ = false;

  AHardwareBuffer *unetPendingBuffer_ = nullptr;
  FaceROI unetPendingRoi_{};
  FaceROI unetPendingRoiUpright_{};
  std::vector<MpNormalizedLandmark> unetPendingOrigLm_;
  std::vector<MpNormalizedLandmark> unetPendingStrokeLm_;

  std::mutex unetResultMutex_;
  std::array<uint8_t, 256 * 256 * 3> completedDeltaRgb_{};
  std::vector<float> completedDeltaUV_;
  std::atomic<bool> hasNewDelta_{false};
  bool deltaReady_ = false;
  std::vector<float> activeDeltaUV_;
  bool faceMissing_ = false;
  std::chrono::steady_clock::time_point faceMissingSince_{};
  const std::vector<float> outlineFade_ = gcn_postprocess::OutlineFade(gcn_postprocess::MeshNeighbors());
  const std::vector<float> smileLineSmoothingWeights_ = gcn_postprocess::ComputeSmileLineWeights(gcn_postprocess::MeshNeighbors());

  void renderLoop();
  void onFrameAvailable(AImageReader *reader);
  void unetWorkerLoop();
};
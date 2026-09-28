#pragma once
#include "head_pose.h"
#include "mediapipe_face_mesh.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <vector>

class StrokeModelInference {
public:
  StrokeModelInference();
  ~StrokeModelInference() = default;

  bool InitializeModelFromBuffer(const void *modelData, size_t modelSize);

  void SetFrameSize(int sensorWidth, int sensorHeight);

  bool PredictStrokeLandmarks(
      const std::vector<MpNormalizedLandmark> &rawInputLandmarks,
      std::vector<MpNormalizedLandmark> &outStrokeLandmarks);

  void ResetLock();

  float EffectLevel() const { return effectLevel_; }

  float ResidualLevel() const { return residualLevel_; }

private:
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "StrokeModelInference"};
  Ort::SessionOptions sessionOptions_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memoryInfo_{
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

  std::vector<float> inputTensorValues_;
  std::vector<float> boundaryWeights_;
  std::vector<std::vector<int>> meshNeighbors_;
  std::vector<int> lipRegion_;

  float sensorWidth_ = 1920.0f;
  float sensorHeight_ = 1080.0f;

  std::vector<float> points_;
  bool locked_ = false;
  float lockWeight_ = 0.0f;
  std::vector<float> lockSum_;
  std::vector<float> lockedDisp_;
  std::vector<float> smoothedDisp_;
  bool isFirstFrame_ = true;
  float lockRamp_ = 0.0f;
  head_pose::FoldGuard foldGuard_;
  float effectLevel_ = 0.0f;
  float residualLevel_ = 0.0f;
  int frameCount_ = 0;

  void InitializeBoundaryWeights();
  void InitializeMeshTopology();
  bool FrontalDroop(const head_pose::Pose &pose, std::vector<float> &out);
  void RefineLock(const head_pose::Pose &pose, float mouthGap);
  void CalmHealthyNose(const head_pose::Pose &pose);
  void SmoothLips();
};

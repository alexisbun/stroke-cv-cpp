#include "stroke_model_inference.h"
#include "face_mesh_triangles.h"
#include "gcn_postprocess.h"
#include "head_pose.h"
#include <array>
#include <iterator>
#include <spdlog/spdlog.h>

namespace {
constexpr float kTrainWidth = 2444.0f;
constexpr float kTrainHeight = 1718.0f;

constexpr float kDroopStrength = 1.0f;

constexpr float kNoseCalm = 0.3f;
constexpr int kNose[] = {1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440};
constexpr int kMidline[] = {0, 13, 14, 17, 18, 200, 199, 175, 152, 4, 6, 168};

constexpr int kLips[] = {61,  146, 91,  181, 84,  17,  314, 405, 321, 375, 291, 185, 40,  39,
                         37,  0,   267, 269, 270, 409, 78,  95,  88,  178, 87,  14,  317, 402,
                         318, 324, 308, 191, 80,  81,  82,  13,  312, 311, 310, 415};
constexpr int kLipSmoothingPasses = 10;

constexpr float kJawBandFreeAngle = 12.0f;

constexpr float kLockMaxTurnTilt = 20.0f;
constexpr float kLockMaxRoll = 20.0f;
constexpr float kLockFullWeightAngle = 8.0f;
constexpr float kOpenMouthWeight = 0.15f;
constexpr float kLockMatureWeight = 10.0f;

constexpr int kFadeInFrames = 6;
constexpr float kSmoothingAlpha = 0.3f;
constexpr float kResidualOpenStart = 0.06f;
constexpr float kResidualOpenEnd = 0.20f;

float Smoothstep(float edge0, float edge1, float x)
{
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::array<float, 3> StableCentre(const std::vector<float>& p)
{
    std::array<float, 3> c{0.0f, 0.0f, 0.0f};
    for (int k : head_pose::kStable)
        for (int a = 0; a < 3; ++a) c[a] += p[k * 3 + a];
    for (float& v : c) v /= static_cast<float>(head_pose::kStableCount);
    return c;
}
} // namespace

StrokeModelInference::StrokeModelInference()
{
    inputTensorValues_.resize(1 * 478 * 3, 0.0f);
    points_.resize(478 * 3, 0.0f);
    lockSum_.resize(478 * 3, 0.0f);
    lockedDisp_.resize(478 * 3, 0.0f);
    smoothedDisp_.resize(478 * 3, 0.0f);
    InitializeBoundaryWeights();
    InitializeMeshTopology();
    const std::vector<float> outline = gcn_postprocess::OutlineFade(meshNeighbors_);
    std::vector<bool> jawBand(NUM_FACE_INDICES / 3);
    for (size_t t = 0; t < jawBand.size(); ++t)
        jawBand[t] = outline[FACE_MESH_TRIANGLES[t * 3]] < 1.0f && outline[FACE_MESH_TRIANGLES[t * 3 + 1]] < 1.0f &&
                     outline[FACE_MESH_TRIANGLES[t * 3 + 2]] < 1.0f;
    foldGuard_.SetIgnoredTriangles(jawBand);
}

void StrokeModelInference::InitializeMeshTopology()
{
    meshNeighbors_ = gcn_postprocess::MeshNeighbors();
}

void StrokeModelInference::InitializeBoundaryWeights()
{
    boundaryWeights_ = gcn_postprocess::BoundaryWeights();
}

bool StrokeModelInference::InitializeModelFromBuffer(const void* modelData, size_t modelSize)
{
    try {
        sessionOptions_.SetInterOpNumThreads(2);
        sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        session_ = std::make_unique<Ort::Session>(
            env_, modelData, modelSize, sessionOptions_
        );

        spdlog::info("ONNX Runtime: StrokeModelInference initialized successfully.");
        return true;
    } catch(const Ort::Exception& e) {
        spdlog::error("ONNX Runtime Init Exception: {}", e.what());
        return false;
    }
}

void StrokeModelInference::SetFrameSize(int sensorWidth, int sensorHeight)
{
    sensorWidth_ = static_cast<float>(sensorWidth);
    sensorHeight_ = static_cast<float>(sensorHeight);
}

void StrokeModelInference::ResetLock()
{
    if (locked_) spdlog::info("Stroke: droop unlocked, waiting for a face");
    locked_ = false;
    lockWeight_ = 0.0f;
    std::fill(lockSum_.begin(), lockSum_.end(), 0.0f);
    isFirstFrame_ = true;
    lockRamp_ = 0.0f;
    effectLevel_ = 0.0f;
    residualLevel_ = 0.0f;
    foldGuard_.Reset();
}

bool StrokeModelInference::FrontalDroop(const head_pose::Pose& pose, std::vector<float>& out)
{
    const float nx = points_[4 * 3 + 0], ny = points_[4 * 3 + 1], nz = points_[4 * 3 + 2];
    for (int i = 0; i < 478; ++i) {
        const auto f = head_pose::Apply(pose.toFrontal, points_[i * 3 + 0] - nx, points_[i * 3 + 1] - ny,
                                        points_[i * 3 + 2] - nz);
        inputTensorValues_[i * 3 + 0] = f[0] / kTrainWidth;
        inputTensorValues_[i * 3 + 1] = f[1] / kTrainHeight;
        inputTensorValues_[i * 3 + 2] = f[2] / kTrainWidth;
    }
    const float dx = inputTensorValues_[468 * 3 + 0] - inputTensorValues_[473 * 3 + 0];
    const float dy = inputTensorValues_[468 * 3 + 1] - inputTensorValues_[473 * 3 + 1];
    const float dz = inputTensorValues_[468 * 3 + 2] - inputTensorValues_[473 * 3 + 2];
    const float scale = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (scale < 1e-6f) return false;
    for (float& v : inputTensorValues_) v /= scale;

    const char* inputNames[] = {"input_landmarks"};
    const char* outputNames[] = {"transformed_landmarks", "displacement_deltas"};
    std::vector<int64_t> inputDims = {1, 478, 3};

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo_, inputTensorValues_.data(), inputTensorValues_.size(),
        inputDims.data(), inputDims.size()
    );

    auto outputTensors = session_->Run(
        Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 2
    );

    const float* rawDeltaPtr = outputTensors[1].GetTensorMutableData<float>();

    std::vector<float> dispX(478), dispY(478), dispZ(478);
    for (int i = 0; i < 478; ++i) {
        dispX[i] = rawDeltaPtr[i * 3 + 0] * scale * kTrainWidth;
        dispY[i] = rawDeltaPtr[i * 3 + 1] * scale * kTrainHeight;
        dispZ[i] = rawDeltaPtr[i * 3 + 2] * scale * kTrainWidth;
    }
    gcn_postprocess::WeightAndRelax(dispX, dispY, dispZ, boundaryWeights_, meshNeighbors_);
    for (int i = 0; i < 478; ++i) {
        out[i * 3 + 0] = dispX[i] / pose.size;
        out[i * 3 + 1] = dispY[i] / pose.size;
        out[i * 3 + 2] = dispZ[i] / pose.size;
    }
    return true;
}

void StrokeModelInference::CalmHealthyNose(const head_pose::Pose& pose)
{
    auto norm2 = [&](int i) {
        const float* d = &lockedDisp_[i * 3];
        return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    };
    const int side = norm2(61) > norm2(291) ? 61 : 291;
    const auto c = StableCentre(points_);
    std::vector<float> x(478);
    for (int i = 0; i < 478; ++i)
        x[i] = head_pose::Apply(pose.toFrontal, points_[i * 3] - c[0], points_[i * 3 + 1] - c[1], points_[i * 3 + 2] - c[2])[0] / pose.size;
    float mid = 0.0f;
    for (int k : kMidline) mid += x[k];
    mid /= static_cast<float>(std::size(kMidline));
    const float sign = x[side] >= mid ? 1.0f : -1.0f;
    auto healthy = [&](int v) { return (x[v] - mid) * sign <= 0.02f; };
    std::vector<float> w(478, 1.0f);
    for (int v : kNose) {
        if (!healthy(v)) continue;
        for (int u : meshNeighbors_[v])
            if (healthy(u)) w[u] = std::min(w[u], 0.5f * (1.0f + kNoseCalm));
    }
    for (int v : kNose)
        if (healthy(v)) w[v] = kNoseCalm;
    for (int i = 0; i < 478; ++i)
        for (int a = 0; a < 3; ++a) lockedDisp_[i * 3 + a] *= w[i];
}

void StrokeModelInference::SmoothLips()
{
    if (lipRegion_.empty()) {
        std::vector<bool> in(478, false);
        for (int v : kLips) {
            in[v] = true;
            for (int u : meshNeighbors_[v]) in[u] = true;
        }
        for (int i = 0; i < 478; ++i)
            if (in[i]) lipRegion_.push_back(i);
    }
    std::vector<float> avg(lipRegion_.size() * 3);
    for (int pass = 0; pass < kLipSmoothingPasses; ++pass) {
        for (size_t k = 0; k < lipRegion_.size(); ++k) {
            const auto& nb = meshNeighbors_[lipRegion_[k]];
            float s[3] = {0.0f, 0.0f, 0.0f};
            for (int u : nb)
                for (int a = 0; a < 3; ++a) s[a] += lockedDisp_[u * 3 + a];
            for (int a = 0; a < 3; ++a) avg[k * 3 + a] = nb.empty() ? lockedDisp_[lipRegion_[k] * 3 + a] : s[a] / nb.size();
        }
        for (size_t k = 0; k < lipRegion_.size(); ++k)
            for (int a = 0; a < 3; ++a) {
                float& d = lockedDisp_[lipRegion_[k] * 3 + a];
                d = 0.5f * d + 0.5f * avg[k * 3 + a];
            }
    }
}

void StrokeModelInference::RefineLock(const head_pose::Pose& pose, float mouthGap)
{
    if (lockWeight_ >= kLockMatureWeight) return;
    const float angle = std::max(std::abs(pose.yaw), std::abs(pose.pitch));
    if (angle > kLockMaxTurnTilt || std::abs(pose.roll) > kLockMaxRoll) return;
    const float poseWeight = 1.0f - Smoothstep(kLockFullWeightAngle, kLockMaxTurnTilt, angle);
    if (poseWeight <= 0.0f) return;

    const float weight = poseWeight * (1.0f - (1.0f - kOpenMouthWeight) * Smoothstep(0.04f, 0.12f, mouthGap));
    std::vector<float> droop(478 * 3);
    if (!FrontalDroop(pose, droop)) return;
    for (size_t k = 0; k < droop.size(); ++k) lockSum_[k] += weight * droop[k];
    lockWeight_ += weight;
    for (size_t k = 0; k < lockSum_.size(); ++k) lockedDisp_[k] = lockSum_[k] / lockWeight_;
    CalmHealthyNose(pose);
    SmoothLips();
    if (!locked_) {
        locked_ = true;
        lockRamp_ = 0.0f;
        isFirstFrame_ = true;
        foldGuard_.Reset();
        spdlog::info("Stroke: droop shown (yaw {:.1f}, pitch {:.1f}, roll {:.1f}, mouth {:.3f})", pose.yaw,
                     pose.pitch, pose.roll, mouthGap);
    }
    if (lockWeight_ >= kLockMatureWeight) spdlog::info("Stroke: droop locked");
}

bool StrokeModelInference::PredictStrokeLandmarks(
    const std::vector<MpNormalizedLandmark>& landmarks,
    std::vector<MpNormalizedLandmark>& strokeLandmarks
)
{
    if (!session_ || landmarks.size() < 478) return false;

    for (int i = 0; i < 478; ++i) {
        points_[i * 3 + 0] = (1.0f - landmarks[i].y) * sensorHeight_;
        points_[i * 3 + 1] = (1.0f - landmarks[i].x) * sensorWidth_;
        points_[i * 3 + 2] = landmarks[i].z * sensorWidth_;
    }
    const head_pose::Pose pose = head_pose::Estimate(points_);
    if (pose.size < 1e-3f) return false;
    const float mouthGap = head_pose::MouthGap(points_, pose.size);
    if (++frameCount_ % 30 == 0) {
        spdlog::debug("Stroke: yaw {:.1f} pitch {:.1f} roll {:.1f} mouth {:.3f} lock {:.1f} level {:.2f}", pose.yaw,
                      pose.pitch, pose.roll, mouthGap, lockWeight_, effectLevel_);
    }

    RefineLock(pose, mouthGap);
    if (!locked_) return false;

    lockRamp_ = std::min(1.0f, lockRamp_ + 1.0f / kFadeInFrames);
    const float fade = head_pose::PoseFade(pose.yaw, pose.pitch) * lockRamp_;
    const head_pose::Mat3 toCurrent = head_pose::Transposed(pose.toFrontal);
    const float gain = pose.size * kDroopStrength * fade;
    for (int i = 0; i < 478; ++i) {
        const auto d = head_pose::Apply(toCurrent, lockedDisp_[i * 3 + 0], lockedDisp_[i * 3 + 1],
                                        lockedDisp_[i * 3 + 2]);
        for (int a = 0; a < 3; ++a) {
            const float v = d[a] * gain;
            smoothedDisp_[i * 3 + a] =
                isFirstFrame_ ? v : kSmoothingAlpha * v + (1.0f - kSmoothingAlpha) * smoothedDisp_[i * 3 + a];
        }
    }
    isFirstFrame_ = false;

    const bool nearFrontal = std::max(std::abs(pose.yaw), std::abs(pose.pitch)) <= kJawBandFreeAngle;
    const float foldScale = foldGuard_.Update(points_, smoothedDisp_, nearFrontal);
    effectLevel_ = fade * foldScale;
    residualLevel_ = effectLevel_ * (1.0f - Smoothstep(kResidualOpenStart, kResidualOpenEnd, mouthGap));

    strokeLandmarks = landmarks;
    for (int i = 0; i < 478; ++i) {
        strokeLandmarks[i].x = landmarks[i].x - foldScale * smoothedDisp_[i * 3 + 1] / sensorWidth_;
        strokeLandmarks[i].y = landmarks[i].y - foldScale * smoothedDisp_[i * 3 + 0] / sensorHeight_;
        strokeLandmarks[i].z = landmarks[i].z + foldScale * smoothedDisp_[i * 3 + 2] / sensorWidth_;
    }
    return true;
}

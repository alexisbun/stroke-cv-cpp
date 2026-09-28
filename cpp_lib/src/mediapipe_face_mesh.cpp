#include "mediapipe_face_mesh.h"
#include <chrono>
#include <cstring>
#include <spdlog/spdlog.h>

namespace {
constexpr float kMinFaceDetectionConfidence = 0.5f;
constexpr float kMinFacePresenceConfidence = 0.5f;
constexpr float kMinTrackingConfidence = 0.5f;
constexpr MpDelegate kDelegate = MP_DELEGATE_GPU;
constexpr int64_t kLandmarkHoldMs = 150;
constexpr int64_t kStatsIntervalMs = 2000;

int64_t NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char* StateName(FaceTrackingState state) {
    switch (state) {
    case FaceTrackingState::kInitializing: return "initializing";
    case FaceTrackingState::kSearching: return "searching";
    case FaceTrackingState::kTracking: return "tracking";
    }
    return "?";
}

void CloseLandmarker(MpFaceLandmarkerPtr landmarker) {
    if (!landmarker) return;
    char* error_msg = nullptr;
    MpFaceLandmarkerClose(landmarker, &error_msg);
    if (error_msg) MpErrorFree(error_msg);
}
} // namespace

static FaceMesh* gFaceMeshInstance = nullptr;

FaceMesh::FaceMesh()
{
    gFaceMeshInstance = this;
    scaledBuffer_.resize(detector_input::kSize * detector_input::kSize * 4);
}

FaceMesh::~FaceMesh()
{
    MpFaceLandmarkerPtr landmarker = nullptr;
    {
        std::lock_guard<std::mutex> lock(landmarkerMutex_);
        landmarker = landmarker_;
        landmarker_ = nullptr;
    }
    CloseLandmarker(landmarker);
    if (gFaceMeshInstance == this) {
        gFaceMeshInstance = nullptr;
    }
}

bool FaceMesh::InitializeFaceLandmarkerFromBuffer(const char* buffer, size_t size) {
    struct MpFaceLandmarkerOptions options;
    std::memset(&options, 0, sizeof(options));

    options.base_options.model_asset_buffer = buffer;
    options.base_options.model_asset_buffer_count = size;
    options.base_options.delegate = kDelegate;
    options.running_mode = MP_RUNNING_MODE_LIVE_STREAM;
    options.num_faces = 1;
    options.min_face_detection_confidence = kMinFaceDetectionConfidence;
    options.min_face_presence_confidence = kMinFacePresenceConfidence;
    options.min_tracking_confidence = kMinTrackingConfidence;
    options.output_face_blendshapes = false;
    options.output_facial_transformation_matrixes = true;
    options.result_callback = FaceMesh::onFaceLandmarksReady;

    const int64_t start = NowMs();
    MpFaceLandmarkerPtr created = nullptr;
    char* error_msg = nullptr;
    MpStatus status = MpFaceLandmarkerCreate(&options, &created, &error_msg);

    if (status != kMpOk) {
        lastError_ = error_msg ? error_msg : "Unknown error during initialization";
        spdlog::error("MediaPipe Init Error: {}", lastError_);
        if (error_msg) MpErrorFree(error_msg);
        return false;
    }

    MpFaceLandmarkerPtr previous = nullptr;
    {
        std::lock_guard<std::mutex> lock(landmarkerMutex_);
        previous = landmarker_;
        landmarker_ = created;
        lastTimestampMs_ = -1;
        awaitingFirstFrame_ = true;
    }
    CloseLandmarker(previous);

    const int64_t now = NowMs();
    {
        std::lock_guard<std::mutex> lock(landmarksMutex_);
        latestLandmarks_.clear();
        searchStartMs_ = now;
    }
    state_.store(FaceTrackingState::kSearching);
    spdlog::info("FaceMesh: landmarker ready in {} ms (delegate={})", now - start,
                 kDelegate == MP_DELEGATE_GPU ? "GPU" : "CPU");
    return true;
}

void FaceMesh::SetRotationDegrees(int degrees) {
    const int normalized = ((degrees % 360) + 360) % 360;
    if (normalized % 90 != 0) {
        spdlog::error("FaceMesh: rotation {} is not a multiple of 90, ignored", degrees);
        return;
    }
    rotationDegrees_.store(normalized);
    spdlog::info("FaceMesh: detector rotation set to {} degrees", normalized);
}

void FaceMesh::ProcessFrame(AHardwareBuffer* hardware_buffer, int64_t timestamp_ms) {
    if (!hardware_buffer) return;

    std::lock_guard<std::mutex> landmarkerLock(landmarkerMutex_);
    if (!landmarker_) return;

    AHardwareBuffer_Desc desc;
    AHardwareBuffer_describe(hardware_buffer, &desc);
    if (!loggedBufferInfo_) {
        spdlog::info("FaceMesh: camera buffer {}x{} format=0x{:x}", desc.width, desc.height, desc.format);
        loggedBufferInfo_ = true;
    }

    if (crop_.srcWidth != static_cast<int>(desc.width) || crop_.srcHeight != static_cast<int>(desc.height)) {
        std::lock_guard<std::mutex> lock(landmarksMutex_);
        crop_ = detector_input::CenterSquare(static_cast<int>(desc.width), static_cast<int>(desc.height));
        spdlog::info("FaceMesh: detector crop {}x{} at ({}, {})", crop_.size, crop_.size, crop_.x, crop_.y);
    }

    const auto prepStart = std::chrono::steady_clock::now();
    bool prepared = false;
    uint32_t planeCount = 0;
    AHardwareBuffer_Planes planes;
    if (AHardwareBuffer_lockPlanes(hardware_buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &planes) == 0) {
        planeCount = planes.planeCount;
        if (planes.planeCount >= 3) {
            detector_input::YuvPlanes yuv;
            yuv.y = static_cast<const uint8_t*>(planes.planes[0].data);
            yuv.u = static_cast<const uint8_t*>(planes.planes[1].data);
            yuv.v = static_cast<const uint8_t*>(planes.planes[2].data);
            yuv.yStride = static_cast<int>(planes.planes[0].rowStride);
            yuv.uStride = static_cast<int>(planes.planes[1].rowStride);
            yuv.vStride = static_cast<int>(planes.planes[2].rowStride);
            yuv.uvPixelStride = static_cast<int>(planes.planes[1].pixelStride);
            prepared = detector_input::FromYuv(yuv, crop_, cropBuffer_, scaledBuffer_.data());
        } else if (planes.planeCount == 1 && desc.format == AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM) {
            prepared = detector_input::FromRgba(static_cast<const uint8_t*>(planes.planes[0].data),
                                                static_cast<int>(planes.planes[0].rowStride), crop_,
                                                scaledBuffer_.data());
        }
        AHardwareBuffer_unlock(hardware_buffer, nullptr);
    }

    if (!prepared) {
        const uint32_t failures = ++statErrors_;
        if (failures == 1 || failures % 300 == 0) {
            spdlog::error("FaceMesh: could not read camera buffer (format=0x{:x}, planes={}), {} failures this window",
                          desc.format, planeCount, failures);
        }
        return;
    }
    statPreprocessMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prepStart).count();
    ++statPreprocessCount_;

    MpImagePtr image = nullptr;
    char* error_msg = nullptr;
    MpStatus status = MpImageCreateFromUint8Data(
        kMpImageFormatSrgba,
        detector_input::kSize,
        detector_input::kSize,
        scaledBuffer_.data(),
        static_cast<int>(scaledBuffer_.size()),
        &image,
        &error_msg
    );

    if (status != kMpOk) {
        spdlog::error("Failed to create MpImage: {}", error_msg ? error_msg : "");
        if (error_msg) MpErrorFree(error_msg);
        ++statErrors_;
        return;
    }

    if (timestamp_ms <= lastTimestampMs_) {
        timestamp_ms = lastTimestampMs_ + 1;
    }
    lastTimestampMs_ = timestamp_ms;

    struct MpImageProcessingOptions processing;
    std::memset(&processing, 0, sizeof(processing));
    processing.has_region_of_interest = 0;
    processing.rotation_degrees = rotationDegrees_.load();

    status = MpFaceLandmarkerDetectAsync(landmarker_, image, &processing, timestamp_ms, &error_msg);
    if (status != kMpOk) {
        spdlog::error("Failed to run FaceLandmarker: {}", error_msg ? error_msg : "");
        if (error_msg) MpErrorFree(error_msg);
        ++statErrors_;
    } else {
        ++statFramesSent_;
    }
    MpImageFree(image);

    const int64_t now = NowMs();
    if (awaitingFirstFrame_) {
        awaitingFirstFrame_ = false;
        std::lock_guard<std::mutex> lock(landmarksMutex_);
        searchStartMs_ = now;
    }
    logStats(now);
}

void FaceMesh::logStats(int64_t nowMs) {
    if (statWindowStartMs_ == 0) {
        statWindowStartMs_ = nowMs;
        return;
    }
    if (nowMs - statWindowStartMs_ < kStatsIntervalMs) return;

    const double prepMs = statPreprocessCount_ > 0 ? statPreprocessMs_ / statPreprocessCount_ : 0.0;
    spdlog::info("FaceMesh stats ({} ms): sent={} face={} empty={} errors={} preprocess={:.2f} ms/frame state={}",
                 nowMs - statWindowStartMs_, statFramesSent_.exchange(0), statFaces_.exchange(0),
                 statEmpty_.exchange(0), statErrors_.exchange(0), prepMs, StateName(state_.load()));
    statPreprocessMs_ = 0.0;
    statPreprocessCount_ = 0;
    statWindowStartMs_ = nowMs;
}

void FaceMesh::onFaceLandmarksReady(MpStatus status, const MpFaceLandmarkerResult* result, MpImagePtr image, int64_t timestamp_ms)
{
    (void)image;
    (void)timestamp_ms;
    if (gFaceMeshInstance) {
        gFaceMeshInstance->handleResult(status, result);
    }
}

void FaceMesh::handleResult(MpStatus status, const MpFaceLandmarkerResult* result) {
    const int64_t now = NowMs();
    const bool hasFace = status == kMpOk && result && result->face_landmarks_count > 0 &&
                         result->face_landmarks[0].landmarks_count > 0;

    std::lock_guard<std::mutex> lock(landmarksMutex_);
    if (!hasFace) {
        ++statEmpty_;
        if (state_.load() == FaceTrackingState::kTracking && now - lastFaceMs_ > kLandmarkHoldMs) {
            latestLandmarks_.clear();
            searchStartMs_ = now;
            state_.store(FaceTrackingState::kSearching);
            spdlog::info("FaceMesh: face lost, searching");
        }
        return;
    }

    ++statFaces_;
    const auto& face = result->face_landmarks[0];
    latestLandmarks_.assign(face.landmarks, face.landmarks + face.landmarks_count);
    for (auto& lm : latestLandmarks_) {
        detector_input::ToFullFrame(lm, crop_);
        lm.name = nullptr;
    }
    if (state_.load() != FaceTrackingState::kTracking) {
        spdlog::info("FaceMesh: face registered after {} ms", now - searchStartMs_);
        state_.store(FaceTrackingState::kTracking);
    }
    lastFaceMs_ = now;
}

bool FaceMesh::GetLatestLandmarks(std::vector<MpNormalizedLandmark>& out_landmarks) {
    std::lock_guard<std::mutex> lock(landmarksMutex_);
    if (latestLandmarks_.size() == 0) {
        return false;
    }
    out_landmarks = latestLandmarks_;
    return true;
}

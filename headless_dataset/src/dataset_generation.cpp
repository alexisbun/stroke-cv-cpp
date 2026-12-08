#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <map>
#include <regex>
#include <iomanip>
#include <sstream>
#include <fstream>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "face_mesh.h"
#include "stroke_model_inference.h"
#include "face_crop.h"
#include <spdlog/spdlog.h>

namespace fs = std::filesystem;

using BoundingBox = FaceROI;

void CropAndResize(
    const uint8_t* srcRgba,
    int srcW,
    int srcH,
    const BoundingBox& bbox,
    uint8_t* dstRgba,
    int dstW,
    int dstH
)
{
    if (!srcRgba || !dstRgba || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || bbox.size <= 0) {
        return;
    }

    float scale = static_cast<float>(bbox.size) / static_cast<float>(dstW);

    for (int dstY = 0; dstY < dstH; ++dstY) {
        float srcY = static_cast<float>(bbox.y) + (static_cast<float>(dstY) + 0.5f) * scale - 0.5f;

        int y0 = static_cast<int>(std::floor(srcY));
        int y1 = y0 + 1;

        float fy = srcY - static_cast<float>(y0);

        y0 = std::clamp(y0, 0, srcH - 1);
        y1 = std::clamp(y1, 0, srcH - 1);

        for (int dstX = 0; dstX < dstW; ++dstX) {
            float srcX = static_cast<float>(bbox.x) + (static_cast<float>(dstX) + 0.5f) * scale - 0.5f;

            int x0 = static_cast<int>(std::floor(srcX));
            int x1 = x0 + 1;

            float fx = srcX - static_cast<float>(x0);

            x0 = std::clamp(x0, 0, srcW - 1);
            x1 = std::clamp(x1, 0, srcW - 1);

            const uint8_t* p00 = srcRgba + (y0 * srcW + x0) * 4;
            const uint8_t* p10 = srcRgba + (y0 * srcW + x1) * 4;
            const uint8_t* p01 = srcRgba + (y1 * srcW + x0) * 4;
            const uint8_t* p11 = srcRgba + (y1 * srcW + x1) * 4;

            uint8_t* dstPixel = dstRgba + (dstY * dstW + dstX) * 4;

            for (int c = 0; c < 4; ++c) {
                float topVal   = p00[c] * (1.0f - fx) + p10[c] * fx;
                float botVal   = p01[c] * (1.0f - fx) + p11[c] * fx;
                float finalVal = topVal * (1.0f - fy) + botVal * fy;

                dstPixel[c] = static_cast<uint8_t>(std::clamp(std::round(finalVal), 0.0f, 255.0f));
            }
        }
    }
}


bool GenerateTriplet(
    const std::string& originalPath, 
    const std::string& syntheticPath, // Synthetic image via Live Portrait (which needs to be cropped as well)
    const std::string& outOriginalPath,
    const std::string& outWarpedPath, 
    const std::string& outSyntheticPath,
    const std::string& outLandmarksPath,
    const std::string& filename, 
    FaceMesh& faceMesh, 
    StrokeModelInference& strokeInference, 
    int cropDim=256) 
{
    if (cropDim != 256) {
        spdlog::error("cropDim must be 256: WarpCropTriangles works on 256x256 crops");
        return false;
    }
    // Load images using stb_image
    int origWidth = 0;
    int origHeight = 0;
    int origChannels = 0; 

    uint8_t* origData = stbi_load(originalPath.c_str(), &origWidth, &origHeight, &origChannels, 4);
    if (!origData) {
        spdlog::info("Failed to load image {}", originalPath);
        return false;
    }

    int synthWidth = 0;
    int synthHeight = 0;
    int synthChannels = 0;

    uint8_t* synthData = stbi_load(syntheticPath.c_str(), &synthWidth, &synthHeight, &synthChannels, 4);
    if (!synthData) {
        spdlog::info("Failed to load image {}", syntheticPath);
        return false;
    }
    // Detect landmarks
    std::vector<MpNormalizedLandmark> rawLandmarks;
    if (!faceMesh.DetectLandmarks(origData, origWidth, origHeight, rawLandmarks)) {
        spdlog::info("Skipping {}: FaceMesh landmark detection failed", filename);
        stbi_image_free(origData);
        stbi_image_free(synthData);
        return false;
    }

    std::vector<MpNormalizedLandmark> synthLandmarks;
    if (!faceMesh.DetectLandmarks(synthData, synthWidth, synthHeight, synthLandmarks)) {
        spdlog::warn("Skipping {}: Synthetic FaceMesh detection failed", filename);
        stbi_image_free(origData);
        stbi_image_free(synthData);
        return false;
    }

    // Predict displacement mesh via GCN
    std::vector<MpNormalizedLandmark> strokeLandmarks;
    if (!strokeInference.PredictStrokeLandmarks(rawLandmarks, strokeLandmarks)) {
        spdlog::error("GCN landmark inference failed for: {}", filename);
        stbi_image_free(origData);
        stbi_image_free(synthData);
        return false;
    }

    if (synthWidth != origWidth || synthHeight != origHeight) {
        spdlog::warn("Skipping {}: LivePortrait image size differs from the original", filename);
        stbi_image_free(origData);
        stbi_image_free(synthData);
        return false;
    }
    BoundingBox bboxOrig = ComputeStrokeROI(rawLandmarks, origWidth, origHeight);
    if (bboxOrig.size <= 0) {
        spdlog::warn("Skipping {}: empty stroke region", filename);
        stbi_image_free(origData);
        stbi_image_free(synthData);
        return false;
    }
    std::vector<uint8_t> cropOrig(cropDim * cropDim * 4);
    std::vector<uint8_t> cropWarp(cropDim * cropDim * 4);
    std::vector<uint8_t> cropSynth(cropDim * cropDim * 4);
    
    CropAndResize(origData, origWidth, origHeight, bboxOrig, cropOrig.data(), cropDim, cropDim);
    CropAndResize(synthData, synthWidth, synthHeight, bboxOrig, cropSynth.data(), cropDim, cropDim);

    std::vector<uint8_t> cropOrigRgb(cropDim * cropDim * 3);
    for (int p = 0; p < cropDim * cropDim; ++p) {
        std::memcpy(&cropOrigRgb[p * 3], &cropOrig[p * 4], 3);
    }
    std::vector<uint8_t> cropWarpRgb(cropDim * cropDim * 3);
    WarpCropTriangles(cropOrigRgb.data(), rawLandmarks, strokeLandmarks, bboxOrig, origWidth, origHeight,
                      cropWarpRgb.data());
    for (int p = 0; p < cropDim * cropDim; ++p) {
        std::memcpy(&cropWarp[p * 4], &cropWarpRgb[p * 3], 3);
        cropWarp[p * 4 + 3] = 255;
    }

    stbi_image_free(origData);
    stbi_image_free(synthData);

    std::string outOrigFile  = (fs::path(outOriginalPath)  / (filename + ".png")).string();
    std::string outWarpFile  = (fs::path(outWarpedPath)    / (filename + ".png")).string();
    std::string outSynthFile = (fs::path(outSyntheticPath) / (filename + ".png")).string();

    stbi_write_png(outOrigFile.c_str(),  cropDim, cropDim, 4, cropOrig.data(),  cropDim * 4);
    stbi_write_png(outWarpFile.c_str(),  cropDim, cropDim, 4, cropWarp.data(),  cropDim * 4);
    stbi_write_png(outSynthFile.c_str(), cropDim, cropDim, 4, cropSynth.data(), cropDim * 4);

    std::ofstream lmFile((fs::path(outLandmarksPath) / (filename + ".txt")).string());
    const float toCrop = static_cast<float>(cropDim) / static_cast<float>(bboxOrig.size);
    for (size_t i = 0; i < rawLandmarks.size() && i < synthLandmarks.size(); ++i) {
        lmFile << (rawLandmarks[i].x * origWidth - bboxOrig.x) * toCrop << ' '
               << (rawLandmarks[i].y * origHeight - bboxOrig.y) * toCrop << ' '
               << (synthLandmarks[i].x * origWidth - bboxOrig.x) * toCrop << ' '
               << (synthLandmarks[i].y * origHeight - bboxOrig.y) * toCrop << '\n';
    }

    return true;
}



int main(int argc, char** argv) {
    spdlog::info("Starting headless dataset pipeline");

    const std::string inputDir = argc > 1 ? argv[1] : "/home/alexis/Desktop/synthetic-dataset/ComfyUI/output/comfyui-output";
    const std::string outputDir = argc > 2 ? argv[2] : "/home/alexis/Desktop/synthetic-dataset/triplet_dataset";

    const std::string facelandmarkerPath = "/home/alexis/git/stroke-cv-cpp/flutter_ui/assets/face_landmarker.task";
    const std::string onnxModelPath = "/home/alexis/git/stroke-cv-cpp/flutter_ui/assets/landmark_displacement_model.onnx";

    const std::string outOrigDir = outputDir + "/original_cropped";
    const std::string outWarpDir = outputDir + "/warped_cropped";
    const std::string outSynthDir = outputDir + "/liveportrait_cropped";
    const std::string outLandmarksDir = outputDir + "/landmarks";

    fs::create_directories(outOrigDir);
    fs::create_directories(outWarpDir);
    fs::create_directories(outSynthDir);
    fs::create_directories(outLandmarksDir);

    spdlog::info("Initializing MediaPipe Face Landmarker...");
    FaceMesh faceMesh;

    if (!faceMesh.InitializeFaceLandmarker(facelandmarkerPath)) {
        spdlog::error("MediaPipe initialization failed: {}", faceMesh.GetError());
        return -1;
    }

    spdlog::info("Initializing ONNX GCN Inference Engine...");
    StrokeModelInference strokeInference;
    if (!strokeInference.InitializeModel(onnxModelPath)) {
        spdlog::error("ONNX model initialization failed: {}", strokeInference.GetError());
        return -1;
    }

    spdlog::info("Scanning input directory for paired images: {}", inputDir);
    std::regex filePattern(R"(result_(\d+)_.*)");
    std::map<int, fs::path> indexedFiles;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (!entry.is_regular_file()) continue;
        std::string filename = entry.path().filename().string();
        std::smatch match;
        if (std::regex_match(filename, match, filePattern)) {
            int idx = std::stoi(match[1].str());
            indexedFiles[idx] = entry.path();
        }
    }

    spdlog::info("Found {} total indexed files in {}", indexedFiles.size(), inputDir);

    spdlog::info("Starting batch triplet generation...");
    int processedCount = 0;
    int failureCount = 0;
    auto startTime = std::chrono::high_resolution_clock::now();

    for (const auto& [idx, origPath] : indexedFiles) {
        if (idx % 2 == 0) continue; // Process pairs starting from odd indices (original images)

        int synthIdx = idx + 1;
        auto it = indexedFiles.find(synthIdx);
        if (it == indexedFiles.end()) {
            spdlog::warn("Missing synthetic pair for index {} (expected {})", idx, synthIdx);
            failureCount++;
            continue;
        }

        int pairIndex = (idx + 1) / 2;
        std::ostringstream oss;
        oss << "sample_" << std::setw(5) << std::setfill('0') << pairIndex;
        std::string filename = oss.str();

        std::string origFile = origPath.string();
        std::string synthFile = it->second.string();

        bool success = GenerateTriplet(
            origFile,
            synthFile,
            outOrigDir,
            outWarpDir,
            outSynthDir,
            outLandmarksDir,
            filename,
            faceMesh,
            strokeInference,
            256
        );

        if (success) {
            processedCount++;
            if (processedCount % 25 == 0) {
                spdlog::info("Progress: Generated {} triplets...", processedCount);
            }
        } else {
            failureCount++;
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = endTime - startTime;
    
    spdlog::info("Dataset Generation Complete");
    spdlog::info("Successfully Generated: {} triplets", processedCount);
    spdlog::info("Failed / Skipped:       {} samples", failureCount);
    spdlog::info("Total Elapsed Time:     {:.2f} seconds", elapsed.count());
    

    return 0;
}
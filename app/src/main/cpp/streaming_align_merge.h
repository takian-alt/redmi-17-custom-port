#pragma once

#include "isp_types.h"

#include <cstdint>
#include <vector>

namespace r17isp {

struct Offset2i {
    int32_t x = 0;
    int32_t y = 0;
};

struct Similarity2D {
    float a = 0.f;   // s * cos(theta) - 1 (delta-x coefficient)
    float b = 0.f;   // s * sin(theta)
    float tx = 0.f;  // shift at image center (cx, cy) in l0 pixels
    float ty = 0.f;
    float cx = 0.f;
    float cy = 0.f;
    bool isActive = false;

    Offset2i warpShiftAt(float px, float py) const {
        const float u = px - cx;
        const float v = py - cy;
        return Offset2i{
            static_cast<int32_t>(std::lround(a * u - b * v + tx)),
            static_cast<int32_t>(std::lround(b * u + a * v + ty))
        };
    }
};

struct AlignmentPyramid {
    int32_t w0 = 0, h0 = 0; // box_down2:   width/2, height/2
    int32_t w1 = 0, h1 = 0; // gauss_down4: w0/4, h0/4
    int32_t w2 = 0, h2 = 0; // gauss_down4: w1/4, h1/4
    std::vector<uint16_t> l0;
    std::vector<uint16_t> l1;
    std::vector<uint16_t> l2;
};

/**
 * Memory-bounded streaming HDR+ aligner & merger (v0.2 — block-free!).
 *
 * Key upgrades over v0.1:
 *  1. Global coarse-to-fine camera translation estimate (l2 -> l1 -> l0) using robust
 *     multi-patch SAD, so smooth walls and repeating textures (mosquito nets, blinds)
 *     never jump into independent rectangular false minima.
 *  2. Local per-tile refinement tightly constrained around global shift (+-4 px in l0 =
 *     +-8 px full-res) with a smoothness penalty favoring coherent motion.
 *  3. 3x3 spatial outlier suppression on tile offsets before merging.
 *  4. Out-of-bounds pixels are skipped (zero weight) instead of edge-clamped (no border streaks!).
 *  5. Strict temporal rejection + whole-frame fallback when handheld shake is too large.
 */
class StreamingAlignMerge {
public:
    static constexpr int32_t kTileSize = 32;
    static constexpr int32_t kTileStep = 16; // half-overlapped tiles
    static constexpr int32_t kWeightScale = 256;

    StreamingAlignMerge() = default;

    bool init(const uint8_t* rawBytes,
              int32_t rowStrideBytes,
              int32_t pixelStrideBytes,
              const FrameMetadata& meta,
              CaptureMode mode,
              ColorProfile profile);

    bool accumulate(const uint8_t* rawBytes,
                    int32_t rowStrideBytes,
                    int32_t pixelStrideBytes,
                    float exposureMulOverride = 0.f);

    std::vector<uint16_t> finalize();

    // Compact 1/4-res over-range HDR highlight ratios [1.0..6.0] (empty unless short-bracket exceeded whiteLevel).
    int32_t hdrMapWidth() const { return hdrMapW_; }
    int32_t hdrMapHeight() const { return hdrMapH_; }
    const std::vector<float>& hdrHighlightMap() const { return hdrMap_; }

    const BurstStats& stats() const { return stats_; }
    const FrameMetadata& metadata() const { return meta_; }
    CaptureMode mode() const { return mode_; }
    int32_t numTilesX() const { return numTx_; }
    int32_t numTilesY() const { return numTy_; }
    const std::vector<Offset2i>& lastOffsets() const { return tileOffsets_; }

private:
    void unpackFrame(const uint8_t* rawBytes,
                     int32_t rowStrideBytes,
                     int32_t pixelStrideBytes,
                     std::vector<uint16_t>& dst) const;

    void buildPyramid(const uint16_t* raw, AlignmentPyramid& pyr) const;

    Offset2i estimateGlobalShift(const AlignmentPyramid& refPyr,
                                 const AlignmentPyramid& altPyr) const;

    Similarity2D estimateGlobalSimilarity(const AlignmentPyramid& refPyr,
                                          const AlignmentPyramid& altPyr,
                                          Offset2i initShift) const;

    static int64_t globalLayerSad(const uint16_t* refLayer,
                                  const uint16_t* altLayer,
                                  int32_t lw, int32_t lh,
                                  int32_t dx, int32_t dy,
                                  int32_t stride);

    static int32_t sad16x16Valid(const uint16_t* refLayer,
                                 const uint16_t* altLayer,
                                 int32_t lw, int32_t lh,
                                 int32_t rx, int32_t ry,
                                 int32_t ax, int32_t ay,
                                 int32_t& validCount);

    void precomputeWindow();

    FrameMetadata meta_{};
    CaptureMode mode_ = CaptureMode::HDR_PLUS;
    ProfileParams params_{};
    BurstStats stats_{};

    int32_t w_ = 0;
    int32_t h_ = 0;
    int32_t numTx_ = 0;
    int32_t numTy_ = 0;
    int32_t numThreads_ = 4;

    float scaleTo16_ = 1.f;

    std::vector<uint16_t> ref_;
    AlignmentPyramid refPyr_;
    AlignmentPyramid altPyr_;
    std::vector<uint16_t> altScratch_;

    std::vector<float> accumNum_;
    std::vector<uint32_t> tileWSum_;
    std::vector<Offset2i> tileOffsets_;
    std::vector<Offset2i> tileOffsetsRaw_;
    std::vector<uint32_t> tileWeights_;

    int32_t hdrMapW_ = 0;
    int32_t hdrMapH_ = 0;
    std::vector<float> hdrMap_;

    uint16_t winLut_[kTileSize]{};
    bool initialized_ = false;
    double totalWeightAccum_ = 0.0;
    int64_t totalTileCount_ = 0;
};

int64_t getCurrentPeakRssKb();

// Fast strided Laplacian variance sharpness score directly on a RAW_SENSOR buffer (zero alloc).
// When hasFace is true, scores inside the detected face rect so lucky-frame selection prioritizes sharp eyes/face.
float computeRawSharpness(const uint8_t* rawBytes,
                          int32_t rowStrideBytes,
                          int32_t pixelStrideBytes,
                          int32_t width,
                          int32_t height,
                          bool hasFace = false,
                          float fx0 = 0.f,
                          float fy0 = 0.f,
                          float fx1 = 0.f,
                          float fy1 = 0.f);

} // namespace r17isp

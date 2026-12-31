#pragma once

#include "isp_types.h"

#include <cstdint>
#include <vector>

namespace r17isp {

struct Offset2i {
    int32_t x = 0;
    int32_t y = 0;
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
 * Memory-bounded streaming HDR+ aligner & merger.
 *
 * Peak memory for 4096x3072 regardless of burst frame count (N=6 or N=12):
 *   ref_       : 24.0 MiB (uint16)
 *   refPyr_    :  6.4 MiB (uint16)
 *   altPyr_    :  6.4 MiB (uint16, reused per alternate frame)
 *   accumNum_  : 48.0 MiB (uint32)
 *   tileWSum_  :  0.2 MiB (uint32)
 *   Total      : ~85 MiB (direct buffer input) / ~109 MiB (padded stride)
 */
class StreamingAlignMerge {
public:
    static constexpr int32_t kTileSize = 32;
    static constexpr int32_t kTileStep = 16; // half-overlapped tiles
    static constexpr int32_t kWeightScale = 256;

    StreamingAlignMerge() = default;

    // Initializes reference frame (frame 0). Copies reference into internal buffer.
    bool init(const uint8_t* rawBytes,
              int32_t rowStrideBytes,
              int32_t pixelStrideBytes,
              const FrameMetadata& meta,
              CaptureMode mode,
              ColorProfile profile);

    // Aligns one alternate frame to ref_, accumulates weighted tiles, and returns.
    // Caller may immediately close/recycle rawBytes after this returns.
    bool accumulate(const uint8_t* rawBytes,
                    int32_t rowStrideBytes,
                    int32_t pixelStrideBytes);

    // Finalizes weighted average into denoised 16-bit Bayer buffer and frees
    // pyramid/accumulator working memory before finishing begins.
    std::vector<uint16_t> finalize();

    // Exposes stats gathered during align/merge.
    const BurstStats& stats() const { return stats_; }
    const FrameMetadata& metadata() const { return meta_; }
    CaptureMode mode() const { return mode_; }
    int32_t numTilesX() const { return numTx_; }
    int32_t numTilesY() const { return numTy_; }

    // Exposed for unit testing exact alignment recovery.
    const std::vector<Offset2i>& lastOffsets() const { return tileOffsets_; }

private:
    void unpackFrame(const uint8_t* rawBytes,
                     int32_t rowStrideBytes,
                     int32_t pixelStrideBytes,
                     std::vector<uint16_t>& dst) const;

    void buildPyramid(const uint16_t* raw, AlignmentPyramid& pyr) const;

    void alignLayer(const uint16_t* refLayer,
                    const uint16_t* altLayer,
                    int32_t lw, int32_t lh,
                    int32_t prevTx, int32_t prevTy,
                    const Offset2i* prevOffsets,
                    Offset2i* curOffsets,
                    int32_t curTx, int32_t curTy,
                    int32_t minPrevX, int32_t maxPrevX,
                    int32_t minPrevY, int32_t maxPrevY) const;

    static int32_t sad16x16(const uint16_t* refLayer,
                            const uint16_t* altLayer,
                            int32_t lw, int32_t lh,
                            int32_t rx, int32_t ry,
                            int32_t ax, int32_t ay);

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

    float scaleTo16_ = 1.f; // Normalizes sensor range (e.g. 10-bit 0..1023) to 0..65535 for thresholds.

    std::vector<uint16_t> ref_;
    AlignmentPyramid refPyr_;
    AlignmentPyramid altPyr_;
    std::vector<uint16_t> altScratch_; // Only allocated if rowStride != width*2 or pixelStride != 2.

    std::vector<uint32_t> accumNum_;
    std::vector<uint32_t> tileWSum_;
    std::vector<Offset2i> tileOffsets_;
    std::vector<uint32_t> tileWeights_; // Quantized [0..kWeightScale]
    std::vector<Offset2i> alignL2_;
    std::vector<Offset2i> alignL1_;

    uint16_t winLut_[kTileSize]{}; // Raised cosine quantized [0..256]
    bool initialized_ = false;
    double totalWeightAccum_ = 0.0;
    int64_t totalTileCount_ = 0;
};

int64_t getCurrentPeakRssKb();

} // namespace r17isp

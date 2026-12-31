#pragma once

#include <algorithm>
#include <cstdint>

namespace r17isp {

enum class CfaPattern : int32_t {
    RGGB = 0,
    GRBG = 1,
    GBRG = 2,
    BGGR = 3,
};

enum class ColorProfile : int32_t {
    PIXEL = 0,
    IPHONE = 1,
};

enum class CaptureMode : int32_t {
    HDR_PLUS = 0,
    NIGHT = 1,
};

struct FrameMetadata {
    int32_t width = 0;
    int32_t height = 0;
    CfaPattern cfa = CfaPattern::RGGB;
    float blackLevel[4] = {64.f, 64.f, 64.f, 64.f}; // Order: (0,0), (1,0), (0,1), (1,1)
    float whiteLevel = 1023.f;
    float wbGains[4] = {1.8f, 1.0f, 1.0f, 1.6f};    // Order: R, G0, G1, B
    float ccm[9] = {                                 // Row-major 3x3 camera->linear sRGB
        1.65f, -0.55f, -0.10f,
       -0.25f,  1.45f, -0.20f,
        0.02f, -0.42f,  1.40f
    };
    int32_t iso = 100;
    int64_t exposureTimeNs = 16666667;
    int32_t rotationDeg = 90;
    bool isFront = false;
};

struct ProfileParams {
    float compression;        // Dynamic range compression factor for local exposure fusion
    float gain;               // Overall exposure lift
    float wbBiasR;            // Profile red WB multiplier
    float wbBiasG;            // Profile green WB multiplier
    float wbBiasB;            // Profile blue WB multiplier
    float contrastStrength;   // Global S-curve strength (1.0 = mild, 1.3 = punchy)
    float blackPoint;         // Toe clip in [0, 0.05]
    float highlightKnee;      // Soft shoulder roll-off threshold in [0.55, 0.90]
    float saturation;         // Post-CCM chroma multiplier
    float warmSkinBoost;      // Subtle hue-aware warmth for skin tones (iPhone profile)
    float sharpenStrength;    // Y-channel DoG unsharp mask strength
    float sharpenHaloClamp;   // Max per-pixel sharpen delta (in [0, 1] scale)
    int chromaDenoisePasses;  // 1 for HDR+, 2 for Night
    float chromaDenoiseSigma; // Bilateral range sigma in [0, 1] luma/chroma units
    float mergeMinDist;       // Temporal L1 distance below which frame weight is maximal
    float mergeMaxDist;       // Temporal L1 distance above which tile is rejected
    float mergeFactor;        // Falloff elongation for temporal weight
};

inline ProfileParams getProfileParams(ColorProfile profile, CaptureMode mode, int32_t iso) {
    // ISO-adaptive noise tolerance for temporal merging (helps Night mode without ghosting).
    const float isoNorm = std::clamp((static_cast<float>(iso) - 100.f) / 1600.f, 0.f, 2.5f);
    const float noiseScale = 1.f + isoNorm * 0.85f;

    ProfileParams p{};
    if (profile == ColorProfile::PIXEL) {
        p.compression = 3.2f;
        p.gain = 1.12f;
        p.wbBiasR = 0.99f;
        p.wbBiasG = 1.00f;
        p.wbBiasB = 1.03f;
        p.contrastStrength = 1.22f;
        p.blackPoint = 0.014f;
        p.highlightKnee = 0.72f;
        p.saturation = 1.10f;
        p.warmSkinBoost = 0.00f;
        p.sharpenStrength = 1.30f;
        p.sharpenHaloClamp = 0.08f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.045f;
    } else { // ColorProfile::IPHONE
        p.compression = 2.4f;
        p.gain = 1.06f;
        p.wbBiasR = 1.025f;
        p.wbBiasG = 1.00f;
        p.wbBiasB = 0.975f;
        p.contrastStrength = 1.09f;
        p.blackPoint = 0.005f;
        p.highlightKnee = 0.64f;
        p.saturation = 1.06f;
        p.warmSkinBoost = 0.030f;
        p.sharpenStrength = 0.85f;
        p.sharpenHaloClamp = 0.06f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.040f;
    }

    if (mode == CaptureMode::NIGHT) {
        p.compression += 1.0f;
        p.gain *= 1.14f;
        p.saturation = std::max(1.0f, p.saturation - 0.04f);
        p.sharpenStrength *= 0.82f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.065f;
    }

    // Thresholds are in 16-bit normalized [0, 65535] mean-L1 space (box_down2 layer 0).
    // Comparable to hdr-plus's 10-bit values scaled by 64x, with ISO-adaptive noise tolerance.
    p.mergeFactor = 640.f * noiseScale;
    p.mergeMinDist = 1400.f * noiseScale;
    p.mergeMaxDist = 11000.f * noiseScale;

    return p;
}

struct BurstStats {
    int32_t framesAccepted = 0;
    int32_t framesRejected = 0;
    float avgTileWeight = 0.f;
    double alignMs = 0.0;
    double mergeMs = 0.0;
    double finishMs = 0.0;
    int64_t peakRssKb = 0;
    float gainmapMinLog2 = 0.f;
    float gainmapMaxLog2 = 2.0f;
};

// Utility to map a (x, y) Bayer site to color index: 0=R, 1=G0, 2=G1, 3=B.
inline int bayerColorIndex(CfaPattern cfa, int x, int y) {
    const int idx = ((y & 1) << 1) | (x & 1);
    switch (cfa) {
        case CfaPattern::RGGB: { static constexpr int map[4] = {0, 1, 2, 3}; return map[idx]; }
        case CfaPattern::GRBG: { static constexpr int map[4] = {1, 0, 3, 2}; return map[idx]; }
        case CfaPattern::GBRG: { static constexpr int map[4] = {2, 3, 0, 1}; return map[idx]; }
        case CfaPattern::BGGR: { static constexpr int map[4] = {3, 2, 1, 0}; return map[idx]; }
    }
    return idx;
}

inline int workerThreadCount() {
    return 4; // Tuned for Helio G91-Ultra (2x Cortex-A75 + 6x Cortex-A55)
}

} // namespace r17isp

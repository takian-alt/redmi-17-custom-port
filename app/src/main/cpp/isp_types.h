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
    float targetMidLuma;      // Linear middle-gray exposure target (0.115-0.135 for rich natural depth)
    float shadowLiftStrength; // Local shadow recovery strength (moderate! prevents milky gray shadows)
    float wbBiasR;            // Profile red WB multiplier
    float wbBiasG;            // Profile green WB multiplier
    float wbBiasB;            // Profile blue WB multiplier
    float contrastStrength;   // Global S-curve contrast strength
    float blackPercentile;    // Lower percentile anchored softly to black target (kills haze)
    float blackFloorTarget;   // Target linear value for blackPercentile (0.004-0.010)
    float highlightKnee;      // Soft shoulder start in linear RGB (0.78-0.86)
    float saturation;         // Post-CCM perceptual chroma multiplier
    float vibrance;           // Gentle saturation boost aimed at muted colors
    float warmSkinBoost;      // Subtle skin warmth (iPhone profile)
    float clarityStrength;    // Mid-frequency micro-contrast (texture depth like Pixel/OPTIK)
    float sharpenStrength;    // Fine-detail Y-channel unsharp mask strength
    float sharpenHaloClamp;   // Max per-pixel sharpen delta in [0, 1]
    int chromaDenoisePasses;  // Perceptual YUV chroma denoise passes
    float chromaDenoiseSigma; // Range sigma in perceptual sRGB YUV space
    float mergeMinDist;       // Temporal L1 below which weight = 1.0 (in 16-bit normalized l0 units)
    float mergeMaxDist;       // Temporal L1 above which tile is strictly rejected (zero ghost/blocks!)
    float mergeFactor;        // Temporal weight falloff elongation
};

inline ProfileParams getProfileParams(ColorProfile profile, CaptureMode mode, int32_t iso) {
    // ISO-adaptive noise tolerance for temporal merging.
    const float isoNorm = std::clamp((static_cast<float>(iso) - 100.f) / 1600.f, 0.f, 2.5f);
    const float noiseScale = 1.f + isoNorm * 0.90f;

    ProfileParams p{};
    if (profile == ColorProfile::PIXEL) {
        p.targetMidLuma = 0.130f;
        p.shadowLiftStrength = 0.22f;
        p.wbBiasR = 0.99f;
        p.wbBiasG = 1.00f;
        p.wbBiasB = 1.015f;
        p.contrastStrength = 1.38f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.006f;
        p.highlightKnee = 0.82f;
        p.saturation = 1.12f;
        p.vibrance = 0.14f;
        p.warmSkinBoost = 0.00f;
        p.clarityStrength = 0.28f;
        p.sharpenStrength = 1.55f;
        p.sharpenHaloClamp = 0.09f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.032f;
    } else { // ColorProfile::IPHONE
        p.targetMidLuma = 0.125f;
        p.shadowLiftStrength = 0.18f;
        p.wbBiasR = 1.015f;
        p.wbBiasG = 1.00f;
        p.wbBiasB = 0.985f;
        p.contrastStrength = 1.28f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.008f;
        p.highlightKnee = 0.78f;
        p.saturation = 1.09f;
        p.vibrance = 0.12f;
        p.warmSkinBoost = 0.022f;
        p.clarityStrength = 0.22f;
        p.sharpenStrength = 1.25f;
        p.sharpenHaloClamp = 0.075f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.030f;
    }

    if (mode == CaptureMode::NIGHT) {
        p.targetMidLuma += 0.028f;
        p.shadowLiftStrength += 0.14f;
        p.contrastStrength = std::max(1.18f, p.contrastStrength - 0.10f);
        p.saturation = std::max(1.04f, p.saturation - 0.04f);
        p.clarityStrength *= 0.80f;
        p.sharpenStrength *= 0.85f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.045f;
    }

    // Strict thresholds in 16-bit normalized [0, 65535] mean-L1 space (box_down2 layer 0).
    // Tight enough to reject misaligned tiles cleanly (zero square blocks!), while still
    // merging genuine noisy static tiles at ISO 400-3200.
    p.mergeFactor = 520.f * noiseScale;
    p.mergeMinDist = 1150.f * noiseScale;
    p.mergeMaxDist = 5200.f * noiseScale;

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
    int32_t lastGlobalShiftX = 0;
    int32_t lastGlobalShiftY = 0;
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

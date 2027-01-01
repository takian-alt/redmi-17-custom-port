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
    float targetMidLuma;      // Linear middle-gray exposure target
    float shadowLiftStrength; // Local shadow recovery strength (moderate, prevents milky fog)
    float wbBiasR;            // Profile red WB multiplier
    float wbBiasG;            // Profile green WB multiplier
    float wbBiasB;            // Profile blue WB multiplier
    float contrastStrength;   // Global S-curve contrast strength
    float blackPercentile;    // Lower percentile anchored softly to deep black target
    float blackFloorTarget;   // Target linear value for blackPercentile
    float highlightKnee;      // Soft filmic shoulder start in linear RGB
    float saturation;         // Post-CCM perceptual chroma multiplier
    float vibrance;           // Selective saturation boost for muted tones (foliage/sky/fabrics)
    float warmSkinBoost;      // Subtle healthy skin-tone warmth
    float skinSharpenFactor;  // Reduces harsh sharpening on flat skin while keeping eyes/hair crisp
    float clarityStrength;    // Mid-frequency micro-contrast (texture depth)
    float sharpenStrength;    // Fine-detail Y-channel unsharp mask strength
    float sharpenHaloClamp;   // Max per-pixel sharpen delta in [0, 1]
    int chromaDenoisePasses;  // Perceptual YUV chroma denoise passes
    float chromaDenoiseSigma; // Range sigma in perceptual sRGB YUV space
    float mergeMinDist;       // Temporal L1 below which weight = 1.0 (16-bit normalized l0)
    float mergeMaxDist;       // Temporal L1 above which tile is rejected
    float mergeFactor;        // Temporal weight falloff elongation
};

inline ProfileParams getProfileParams(ColorProfile profile, CaptureMode mode, int32_t iso, bool isFront = false) {
    // ISO-adaptive noise tolerance for temporal merging.
    const float isoNorm = std::clamp((static_cast<float>(iso) - 100.f) / 1600.f, 0.f, 2.5f);
    const float noiseScale = 1.f + isoNorm * 0.90f;

    ProfileParams p{};
    if (profile == ColorProfile::PIXEL) {
        // Google Pixel look: clean neutral whites (fixed cool cast!), rich blacks, crisp micro-contrast,
        // vibrant sky & foliage, natural healthy skin tones.
        p.targetMidLuma = 0.135f;
        p.shadowLiftStrength = 0.18f;
        p.wbBiasR = 1.015f;
        p.wbBiasG = 0.995f;
        p.wbBiasB = 0.965f;
        p.contrastStrength = 1.46f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.003f;
        p.highlightKnee = 0.85f;
        p.saturation = 1.13f;
        p.vibrance = 0.16f;
        p.warmSkinBoost = 0.012f;
        p.skinSharpenFactor = 0.58f;
        p.clarityStrength = 0.30f;
        p.sharpenStrength = 1.60f;
        p.sharpenHaloClamp = 0.095f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.032f;
    } else { // ColorProfile::IPHONE
        // Apple iPhone look: warm-natural whites & cream walls, flattering skin tones,
        // matched bright highlight headroom, rich shadows, smooth natural detail.
        p.targetMidLuma = 0.138f;
        p.shadowLiftStrength = 0.16f;
        p.wbBiasR = 1.035f;
        p.wbBiasG = 0.995f;
        p.wbBiasB = 0.945f;
        p.contrastStrength = 1.40f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.004f;
        p.highlightKnee = 0.86f;
        p.saturation = 1.11f;
        p.vibrance = 0.14f;
        p.warmSkinBoost = 0.026f;
        p.skinSharpenFactor = 0.48f;
        p.clarityStrength = 0.25f;
        p.sharpenStrength = 1.42f;
        p.sharpenHaloClamp = 0.085f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.032f;
    }

    // Front selfie camera (8 MP BGGR, fixed focus): flatter faces gracefully without harsh pore grit.
    if (isFront) {
        p.shadowLiftStrength += 0.05f;
        p.clarityStrength *= 0.72f;
        p.sharpenStrength *= 0.82f;
        p.skinSharpenFactor *= 0.85f;
        p.chromaDenoiseSigma *= 1.15f;
    }

    if (mode == CaptureMode::NIGHT) {
        p.targetMidLuma += 0.026f;
        p.shadowLiftStrength += 0.12f;
        p.contrastStrength = std::max(1.24f, p.contrastStrength - 0.10f);
        p.saturation = std::max(1.06f, p.saturation - 0.04f);
        p.clarityStrength *= 0.80f;
        p.sharpenStrength *= 0.85f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.045f;
    }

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

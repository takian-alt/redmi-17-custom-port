#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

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
    SIGNATURE = 2, // Hybrid default: iPhone warm-natural color/skin/highlights + Pixel crisp detail/shadows
};

enum class CaptureMode : int32_t {
    HDR_PLUS = 0,
    NIGHT = 1,
};

// Standard Android Camera2 SENSOR_NOISE_PROFILE semantics:
// Coefficients [S, O] are ALREADY in [0..1] linear space INCLUDING the frame's current gain!
//   variance(y_lin) = max(O, S * y_lin + O)
struct NoiseModel {
    float s[4] = {0.f, 0.f, 0.f, 0.f}; // Shot noise slope per Bayer color (R, G0, G1, B)
    float o[4] = {0.f, 0.f, 0.f, 0.f}; // Read noise offset per Bayer color
    bool fromHal = false;
};

struct LensShadingMap {
    int32_t rows = 0;
    int32_t cols = 0;
    // Row-major grid of gains, 4 floats per cell in (R, G0, G1, B) order.
    std::vector<float> gains;

    bool valid() const {
        return rows >= 2 && cols >= 2 &&
               gains.size() == static_cast<size_t>(rows) * static_cast<size_t>(cols) * 4u;
    }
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
    NoiseModel noise;
    LensShadingMap lsc;
    int32_t iso = 100;
    int64_t exposureTimeNs = 16666667;
    int32_t rotationDeg = 90;
    bool isFront = false;
    bool useGpuFinish = true;
};

// Returns calibrated noise model (uses Camera2 SENSOR_NOISE_PROFILE when valid,
// otherwise a conservative empirical Helio G91-Ultra / small-sensor ISO fallback).
inline NoiseModel effectiveNoiseModel(const FrameMetadata& meta) {
    if (meta.noise.fromHal) {
        bool sane = false;
        for (int i = 0; i < 4; ++i) {
            if (meta.noise.s[i] > 1e-8f || meta.noise.o[i] > 1e-8f) {
                sane = true;
                break;
            }
        }
        if (sane) return meta.noise;
    }
    const float g = std::clamp(static_cast<float>(meta.iso) / 100.f, 1.f, 32.f);
    // Empirical [0..1] linear noise curve for a ~1/2.5" binned mobile CMOS sensor.
    const float sVal = std::clamp(1.8e-4f * g, 1e-5f, 0.015f);
    const float oVal = std::clamp(2.5e-5f * g * g, 1e-6f, 0.008f);
    NoiseModel fb;
    for (int i = 0; i < 4; ++i) {
        fb.s[i] = sVal;
        fb.o[i] = oVal;
    }
    fb.fromHal = false;
    return fb;
}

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
    float lumaDenoiseStrength;// Noise-model-driven edge-aware luma denoise scale (smooths flat walls!)
    float wienerC;            // Wiener frequency shrinkage aggressiveness (1.0 HDR+, 1.4 Night)
    float mergeMinDist;       // Temporal L1 below which weight = 1.0 (16-bit normalized l0)
    float mergeMaxDist;       // Temporal L1 above which tile is rejected
    float mergeFactor;        // Temporal weight falloff elongation
};

inline ProfileParams getProfileParams(ColorProfile profile, CaptureMode mode, int32_t iso, bool isFront = false) {
    const float isoNorm = std::clamp((static_cast<float>(iso) - 100.f) / 1600.f, 0.f, 2.5f);
    const float noiseScale = 1.f + isoNorm * 0.90f;

    ProfileParams p{};
    if (profile == ColorProfile::SIGNATURE) {
        // Unified Flagship Hybrid (v0.3 default):
        //   - iPhone's warm-natural white balance, flattering skin tones & smooth highlight roll-off
        //   - Pixel's crisp micro-contrast, rich clean shadows & RCD detail
        p.targetMidLuma = 0.137f;
        p.shadowLiftStrength = 0.17f;
        p.wbBiasR = 1.028f;
        p.wbBiasG = 0.995f;
        p.wbBiasB = 0.952f;
        p.contrastStrength = 1.44f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.0035f;
        p.highlightKnee = 0.86f;
        p.saturation = 1.12f;
        p.vibrance = 0.15f;
        p.warmSkinBoost = 0.020f;
        p.skinSharpenFactor = 0.52f;
        p.clarityStrength = 0.28f;
        p.sharpenStrength = 1.50f;
        p.sharpenHaloClamp = 0.088f;
        p.chromaDenoisePasses = 1;
        p.chromaDenoiseSigma = 0.032f;
        p.lumaDenoiseStrength = 1.15f;
    } else if (profile == ColorProfile::PIXEL) {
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
        p.lumaDenoiseStrength = 1.00f;
    } else { // ColorProfile::IPHONE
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
        p.lumaDenoiseStrength = 1.25f;
    }

    p.wienerC = 1.0f;

    if (isFront) {
        p.shadowLiftStrength += 0.05f;
        p.clarityStrength *= 0.72f;
        p.sharpenStrength *= 0.82f;
        p.skinSharpenFactor *= 0.85f;
        p.chromaDenoiseSigma *= 1.15f;
        p.lumaDenoiseStrength *= 1.15f;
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
        p.lumaDenoiseStrength *= 1.35f;
        p.wienerC = 1.4f;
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
    int32_t hotPixelsFixed = 0;
    bool lscApplied = false;
    bool noiseProfileFromHal = false;
    bool usedVulkanGpu = false;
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

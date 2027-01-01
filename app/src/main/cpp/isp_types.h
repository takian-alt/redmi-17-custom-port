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
// and fixes the real Redmi 17 / MediaTek mt6768 HAL bug where read-noise offset O == 0.0!).
inline NoiseModel effectiveNoiseModel(const FrameMetadata& meta) {
    const float g = std::clamp(static_cast<float>(meta.iso) / 100.f, 1.f, 32.f);
    // Calibrated read-noise floor for Redmi 17 (mt6768) small CMOS sensors (front sensor is smaller).
    const float oFloor = std::clamp((meta.isFront ? 3.4e-5f : 2.2e-5f) * g * g, 1e-6f, 0.012f);
    const float sFallback = std::clamp((meta.isFront ? 2.4e-4f : 2.1e-4f) * g, 1e-5f, 0.020f);

    if (meta.noise.fromHal) {
        bool sane = false;
        for (int i = 0; i < 4; ++i) {
            if (meta.noise.s[i] > 1e-8f || meta.noise.o[i] > 1e-8f) {
                sane = true;
                break;
            }
        }
        if (sane) {
            NoiseModel fixed = meta.noise;
            for (int i = 0; i < 4; ++i) {
                if (fixed.s[i] < 1e-7f) fixed.s[i] = sFallback;
                if (fixed.o[i] < 1e-6f) fixed.o[i] = oFloor;
            }
            return fixed;
        }
    }
    NoiseModel fb;
    for (int i = 0; i < 4; ++i) {
        fb.s[i] = sFallback;
        fb.o[i] = oFloor;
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
    int chromaDenoisePasses;  // Multi-scale YUV passes (1=5x5, 2=5x5+9x9, 3=5x5+9x9+13x13)
    float chromaDenoiseSigma; // Range sigma in perceptual sRGB YUV space
    float lumaDenoiseStrength;// Fine 5x5 noise-model-driven edge-aware luma denoise scale
    float atrousLumaScale;    // Scale factor for Pass 1 (9x9 À-Trous) medium-frequency mottle denoise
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
        // Unified Flagship Hybrid (v0.4 tuned on real indoor + outdoor + selfie shots):
        //   - Neutral crisp whites (stops warm-LED peach wall & yellow sunlight shift)
        //   - Balanced sparkling headroom + rich clean shadows + multi-scale denoise
        p.targetMidLuma = 0.146f;
        p.shadowLiftStrength = 0.21f;
        p.wbBiasR = 1.008f;
        p.wbBiasG = 0.997f;
        p.wbBiasB = 0.986f;
        p.contrastStrength = 1.42f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.0035f;
        p.highlightKnee = 0.87f;
        p.saturation = 1.07f;
        p.vibrance = 0.12f;
        p.warmSkinBoost = 0.018f;
        p.skinSharpenFactor = 0.48f;
        p.clarityStrength = 0.27f;
        p.sharpenStrength = 1.48f;
        p.sharpenHaloClamp = 0.088f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.033f;
        p.lumaDenoiseStrength = 1.25f;
        p.atrousLumaScale = 0.95f;
    } else if (profile == ColorProfile::PIXEL) {
        p.targetMidLuma = 0.144f;
        p.shadowLiftStrength = 0.22f;
        p.wbBiasR = 1.000f;
        p.wbBiasG = 0.998f;
        p.wbBiasB = 0.996f;
        p.contrastStrength = 1.45f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.003f;
        p.highlightKnee = 0.86f;
        p.saturation = 1.08f;
        p.vibrance = 0.13f;
        p.warmSkinBoost = 0.010f;
        p.skinSharpenFactor = 0.54f;
        p.clarityStrength = 0.29f;
        p.sharpenStrength = 1.56f;
        p.sharpenHaloClamp = 0.095f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.032f;
        p.lumaDenoiseStrength = 1.15f;
        p.atrousLumaScale = 0.90f;
    } else { // ColorProfile::IPHONE
        p.targetMidLuma = 0.148f;
        p.shadowLiftStrength = 0.19f;
        p.wbBiasR = 1.018f;
        p.wbBiasG = 0.996f;
        p.wbBiasB = 0.972f;
        p.contrastStrength = 1.38f;
        p.blackPercentile = 0.006f;
        p.blackFloorTarget = 0.004f;
        p.highlightKnee = 0.87f;
        p.saturation = 1.06f;
        p.vibrance = 0.11f;
        p.warmSkinBoost = 0.024f;
        p.skinSharpenFactor = 0.44f;
        p.clarityStrength = 0.24f;
        p.sharpenStrength = 1.40f;
        p.sharpenHaloClamp = 0.085f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.034f;
        p.lumaDenoiseStrength = 1.35f;
        p.atrousLumaScale = 1.00f;
    }

    p.wienerC = 1.0f;

    if (isFront) {
        // Front camera (BGGR, 3.65x2.74 mm, f/2.05) needs stronger shadow luma & chroma cleanup
        // to eliminate dark headboard/background grain while keeping eyes & hair razor sharp.
        p.shadowLiftStrength += 0.06f;
        p.clarityStrength *= 0.72f;
        p.sharpenStrength *= 0.80f;
        p.skinSharpenFactor *= 0.80f;
        p.chromaDenoisePasses = 3;
        p.chromaDenoiseSigma *= 1.25f;
        p.lumaDenoiseStrength *= 1.38f;
        p.atrousLumaScale *= 1.28f;
    }

    if (mode == CaptureMode::NIGHT) {
        p.targetMidLuma += 0.026f;
        p.shadowLiftStrength += 0.12f;
        p.contrastStrength = std::max(1.24f, p.contrastStrength - 0.10f);
        p.saturation = std::max(1.04f, p.saturation - 0.03f);
        p.clarityStrength *= 0.80f;
        p.sharpenStrength *= 0.85f;
        p.chromaDenoisePasses = 3;
        p.chromaDenoiseSigma = std::max(p.chromaDenoiseSigma, 0.046f);
        p.lumaDenoiseStrength *= 1.40f;
        p.atrousLumaScale *= 1.45f;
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
    bool subpixelActive = false;
    float refSharpnessScore = 0.f;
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

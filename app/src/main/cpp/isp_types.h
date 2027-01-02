#pragma once

#include <algorithm>
#include <cmath>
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
    bool autoLighting = true;
    bool highlightGuard = true;
    int32_t detailPreset = 1; // 0=Soft, 1=Auto/Balanced, 2=Crisp
    // Optional normalized [0..1] primary detected face rect in raw sensor coordinates (for backlit face protection).
    bool hasFace = false;
    float faceRect[4] = {0.f, 0.f, 0.f, 0.f}; // x0, y0, x1, y1
    // Optional isolated AutoSceneController overlays (default 0.0f = bit-for-bit identical baseline!).
    float naturalBlend = 0.f;      // [0.0..1.0] smooth Rich -> Natural portrait blend
    float dehazeBlackShift = 0.f;  // [0.0..0.025] floor for adaptive front black anchor
    // Optional 1/4-res over-range HDR highlight ratio map [1.0..6.0] from short-exposure brackets (3 MiB lazy).
    int32_t hdrMapW = 0;
    int32_t hdrMapH = 0;
    const float* hdrHighlightMap = nullptr;
    // Phase E (H1): optional ISO >= 1600 horizontal row-banding suppression (feature-flagged).
    bool enableRowBandingFix = false;
    // Phase E (H4): enable true unclamped HDR gainmap headroom (1..8x) from float short brackets.
    bool enableTrueHdrGainmap = true;
};

// Returns calibrated noise model (uses Camera2 SENSOR_NOISE_PROFILE when valid,
// and fixes the real Redmi 17 / MediaTek mt6768 HAL bug where read-noise offset O == 0.0!).
inline NoiseModel effectiveNoiseModel(const FrameMetadata& meta) {
    const float g = std::clamp(static_cast<float>(meta.iso) / 100.f, 1.f, 32.f);
    // Calibrated read-noise floor for Redmi 17 (mt6768) small CMOS sensors:
    // strong Wiener SNR without turning faces or hair waxy.
    const float oFloor = std::clamp((meta.isFront ? 2.2e-5f : 2.0e-5f) * g * g, 1e-6f, 0.010f);
    const float sFallback = std::clamp((meta.isFront ? 2.2e-4f : 2.0e-4f) * g, 1e-5f, 0.018f);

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
    float orangeSkinDesat;    // Reduces warm/orange oversaturation in ~15-40 deg HSV skin band (front)
    float skinSharpenFactor;  // Reduces harsh sharpening on flat skin while keeping eyes/hair crisp
    float clarityStrength;    // Mid-frequency micro-contrast (texture depth)
    float sharpenStrength;    // Fine-detail Y-channel unsharp mask strength
    float sharpenHaloClamp;   // Max per-pixel sharpen delta in [0, 1]
    int chromaDenoisePasses;  // Multi-scale YUV chroma passes (stronger Cb/Cr cleanup, light Y!)
    float chromaDenoiseSigma; // Range sigma in perceptual sRGB YUV space
    float chromaEdgeWeight = 3.0f; // Chroma-diff penalty in Stage 2 NR (ramps 3.0 -> 0.55 above effIso 500)
    float shadowChromaSigma;  // Extra wide-radius shadow-only Cb/Cr bilateral sigma (front selfie darks / high effISO)
    bool chromaMedianPrepass; // 3x3 U/V median pre-pass when effectiveIso > 1000 (kills impulse chroma spikes)
    float lumaDenoiseStrength;// Light edge-aware 5x5 luma denoise scale (preserves texture!)
    float atrousLumaScale;    // Scale factor for Pass 1 (9x9 À-Trous) medium-frequency mottle denoise
    float wienerC;            // Wiener frequency shrinkage aggressiveness (1.0 HDR+, 1.4 Night)
    float mergeMinDist;       // Temporal L1 below which weight = 1.0 (16-bit normalized l0)
    float mergeMaxDist;       // Temporal L1 above which tile is rejected
    float mergeFactor;        // Temporal weight falloff elongation
};

// Rear Signature profile — locked to the proven Redmi 17 rear-camera baseline (DO NOT REGRESS).
struct RearSignatureConfig {
    static ProfileParams build() {
        ProfileParams p{};
        p.targetMidLuma = 0.168f;
        p.shadowLiftStrength = 0.28f;
        p.wbBiasR = 1.010f;
        p.wbBiasG = 0.997f;
        p.wbBiasB = 0.985f;
        p.contrastStrength = 1.44f;
        p.blackPercentile = 0.012f;
        p.blackFloorTarget = 0.0020f;
        p.highlightKnee = 0.84f;
        p.saturation = 1.09f;
        p.vibrance = 0.14f;
        p.warmSkinBoost = 0.0f;       // Neutral-warm rather than orange indoor skin
        p.orangeSkinDesat = 0.060f;   // 6% saturation ceiling in ~15°-40° skin band (both lenses)
        p.skinSharpenFactor = 0.62f;
        p.clarityStrength = 0.32f;
        p.sharpenStrength = 1.72f;
        p.sharpenHaloClamp = 0.082f;  // Tighter halo clamp on high-contrast black-on-white text edges
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.036f;
        p.shadowChromaSigma = 0.0f;
        p.lumaDenoiseStrength = 1.02f;
        p.atrousLumaScale = 0.68f;
        p.wienerC = 1.0f;
        return p;
    }
};

// Front Signature profile (R17_HDR_PLUS_SIGNATURE for LENS_FACING_FRONT, BGGR fixed-focus):
//   - Eliminates green/magenta chroma speckling in dark hair/jacket/headboard via ISO-scaled split YCbCr denoise
//   - Cuts backlit lens veiling glare with adaptive 1.6% black anchor + gentle filmic S-curve
//   - Neutralizes orange skin cast (~6.5% desat in 15-40 deg hue band) and keeps skin pore texture natural
struct FrontSignatureConfig {
    static ProfileParams build(int32_t iso, float effMergedFrames) {
        const float isoF = static_cast<float>(std::max(50, iso));
        // Aggressive chroma ramp starting at ISO >= 400.
        const float highIsoRamp = std::clamp((isoF - 250.f) / 800.f, 0.f, 2.2f);
        // More merged frames -> cleaner raw signal -> slightly lighter denoise to keep crisp texture.
        const float frameFactor = std::clamp(std::sqrt(5.f / std::max(1.f, effMergedFrames)), 0.78f, 1.45f);

        ProfileParams p{};
        p.targetMidLuma = 0.188f;     // ~+0.16 EV brighter face target than rear in dim rooms
        p.shadowLiftStrength = 0.40f; // Gentle lift keeps dark hair/headboard textured without crushing
        p.wbBiasR = 1.000f;          // Neutral-warm rather than overly warm/orange
        p.wbBiasG = 0.999f;
        p.wbBiasB = 0.995f;
        p.contrastStrength = 1.46f;  // Gentle filmic S-curve depth without crushing shadows
        p.blackPercentile = 0.016f;  // Pin darkest ~1.6% (1%-2% spec) to cut veiling glare
        p.blackFloorTarget = 0.0014f;
        p.highlightKnee = 0.78f;     // Softer roll-off preserves bright cream/white clothing folds
        p.saturation = 1.06f;
        p.vibrance = 0.12f;
        p.warmSkinBoost = 0.0f;      // Disable orange warmth boost on front camera
        p.orangeSkinDesat = 0.065f;  // 6.5% reduction in 15-40 deg skin hue band (within 5%-8% spec)
        p.skinSharpenFactor = 0.55f; // Protect cheeks/forehead from gritty sharpening
        p.clarityStrength = 0.28f;
        p.sharpenStrength = 1.76f;   // Crisp eyes, hair, beard where local variance is high
        p.sharpenHaloClamp = 0.088f;
        p.chromaDenoisePasses = 3;
        p.chromaDenoiseSigma = (0.060f + 0.026f * highIsoRamp) * frameFactor;
        p.shadowChromaSigma = (0.105f + 0.055f * highIsoRamp) * frameFactor;
        p.lumaDenoiseStrength = (0.68f + 0.18f * highIsoRamp) * frameFactor; // Light, edge-aware Y denoise
        p.atrousLumaScale = 0.45f;
        p.wienerC = 1.15f;
        return p;
    }
};

inline ProfileParams getProfileParams(ColorProfile profile,
                                      CaptureMode mode,
                                      int32_t iso,
                                      bool isFront = false,
                                      float effMergedFrames = 5.0f) {
    const float isoNorm = std::clamp((static_cast<float>(iso) - 100.f) / 1600.f, 0.f, 2.5f);
    const float noiseScale = 1.f + isoNorm * 0.90f;

    ProfileParams p{};
    if (profile == ColorProfile::SIGNATURE) {
        p = isFront
            ? FrontSignatureConfig::build(iso, effMergedFrames)
            : RearSignatureConfig::build();
    } else if (profile == ColorProfile::PIXEL) {
        p.targetMidLuma = 0.165f;
        p.shadowLiftStrength = 0.30f;
        p.wbBiasR = 1.000f;
        p.wbBiasG = 0.998f;
        p.wbBiasB = 0.996f;
        p.contrastStrength = 1.48f;
        p.blackPercentile = 0.012f;
        p.blackFloorTarget = 0.0018f;
        p.highlightKnee = 0.83f;
        p.saturation = 1.10f;
        p.vibrance = 0.15f;
        p.warmSkinBoost = 0.010f;
        p.orangeSkinDesat = 0.0f;
        p.skinSharpenFactor = 0.66f;
        p.clarityStrength = 0.35f;
        p.sharpenStrength = 1.82f;
        p.sharpenHaloClamp = 0.098f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.035f;
        p.shadowChromaSigma = 0.0f;
        p.lumaDenoiseStrength = 0.90f;
        p.atrousLumaScale = 0.56f;
        p.wienerC = 1.0f;
    } else { // ColorProfile::IPHONE
        p.targetMidLuma = 0.170f;
        p.shadowLiftStrength = 0.25f;
        p.wbBiasR = 1.020f;
        p.wbBiasG = 0.996f;
        p.wbBiasB = 0.972f;
        p.contrastStrength = 1.40f;
        p.blackPercentile = 0.012f;
        p.blackFloorTarget = 0.0025f;
        p.highlightKnee = 0.85f;
        p.saturation = 1.08f;
        p.vibrance = 0.12f;
        p.warmSkinBoost = 0.025f;
        p.orangeSkinDesat = 0.0f;
        p.skinSharpenFactor = 0.58f;
        p.clarityStrength = 0.28f;
        p.sharpenStrength = 1.62f;
        p.sharpenHaloClamp = 0.088f;
        p.chromaDenoisePasses = 2;
        p.chromaDenoiseSigma = 0.037f;
        p.shadowChromaSigma = 0.0f;
        p.lumaDenoiseStrength = 1.00f;
        p.atrousLumaScale = 0.66f;
        p.wienerC = 1.0f;
    }

    // Apply front-camera safeguards for non-SIGNATURE profiles too (PIXEL/IPHONE).
    if (isFront && profile != ColorProfile::SIGNATURE) {
        const float isoF = static_cast<float>(std::max(50, iso));
        const float highIsoRamp = std::clamp((isoF - 250.f) / 800.f, 0.f, 2.2f);
        const float frameFactor = std::clamp(std::sqrt(5.f / std::max(1.f, effMergedFrames)), 0.78f, 1.45f);
        p.blackPercentile = 0.016f;
        p.blackFloorTarget = 0.0014f;
        p.shadowLiftStrength += 0.06f;
        p.clarityStrength *= 0.92f;
        p.sharpenStrength *= 1.04f;
        p.skinSharpenFactor = std::min(0.62f, p.skinSharpenFactor);
        p.orangeSkinDesat = 0.060f;
        p.warmSkinBoost = 0.0f;
        p.chromaDenoisePasses = 3;
        p.chromaDenoiseSigma = (p.chromaDenoiseSigma * 1.45f + 0.022f * highIsoRamp) * frameFactor;
        p.shadowChromaSigma = (0.080f + 0.042f * highIsoRamp) * frameFactor;
        p.lumaDenoiseStrength *= 0.72f;
        p.atrousLumaScale *= 0.50f;
    }

    if (mode == CaptureMode::NIGHT) {
        // R17_NIGHT_SIGNATURE: keep authentic night contrast (no "day-for-night" lavender-gray sky!).
        // Lower targetMidLuma & shadow lift vs old +0.026/+0.12; pin bottom ~2.5% to deep neutral black.
        p.targetMidLuma -= 0.020f;
        p.shadowLiftStrength += 0.04f;
        p.blackPercentile = 0.025f;
        p.blackFloorTarget = 0.0008f;
        p.contrastStrength = std::max(1.34f, p.contrastStrength - 0.04f);
        p.saturation = std::max(1.03f, p.saturation - 0.04f);
        p.highlightKnee = std::min(p.highlightKnee, 0.78f);
        p.clarityStrength *= 0.85f;
        p.sharpenStrength *= 0.90f;
        p.chromaDenoisePasses = 3;
        p.chromaDenoiseSigma = std::max(p.chromaDenoiseSigma, isFront ? 0.082f : 0.068f);
        // Enable aggressive shadow-only Cb/Cr bilateral cleanup on BOTH rear & front in NIGHT mode
        // so high-ISO red/blue read noise in flat dark skies stays neutral dark gray/black (zero lavender!).
        p.shadowChromaSigma = std::max(p.shadowChromaSigma, isFront ? 0.125f : 0.110f);
        p.lumaDenoiseStrength *= isFront ? 1.35f : 1.55f;
        p.atrousLumaScale *= isFront ? 1.45f : 1.75f;
        p.wienerC = 1.4f;
    }

    // Continuous smooth lerp across ISO 100 -> 3200 (zero jarring step jumps).
    // NIGHT keeps full noise-reduction tile acceptance while per-pixel ghostThresh handles walking pedestrians.
    p.mergeFactor = 380.f * noiseScale;
    p.mergeMinDist = 750.f * noiseScale;
    p.mergeMaxDist = 2900.f * noiseScale;

    // Effective-ISO scaling (P0-2 + P1-N2): accounts for actual merged frame count so parallax/single-frame
    // fallbacks and high-ISO HDR+ shots (e.g. ISO 1657 1/8 or ISO 3212) stay chroma-clean while leaving
    // low-ISO merged RearSignatureConfig/FrontSignatureConfig baselines bit-for-bit untouched.
    const float effIso = static_cast<float>(std::max(50, iso)) / std::sqrt(std::max(1.0f, effMergedFrames));
    const float chromaEdgeT = std::clamp((effIso - 500.f) / 500.f, 0.f, 1.f);
    p.chromaEdgeWeight = 3.0f - 2.45f * chromaEdgeT; // 3.0 at effIso <= 500 -> 0.55 at effIso >= 1000
    if (!isFront && mode == CaptureMode::HDR_PLUS && effIso > 500.f) {
        const float hiT = std::clamp((effIso - 500.f) / 1100.f, 0.f, 2.0f);
        p.chromaDenoisePasses = std::max(p.chromaDenoisePasses, 3);
        p.chromaDenoiseSigma = std::max(p.chromaDenoiseSigma, 0.036f + 0.048f * hiT);
        p.shadowChromaSigma = std::max(p.shadowChromaSigma, 0.055f + 0.080f * hiT);
    }
    if (effIso > 1000.f) {
        p.chromaMedianPrepass = true;
        const float extremeT = std::clamp((effIso - 1000.f) / 1200.f, 0.f, 1.5f);
        p.chromaDenoiseSigma = std::max(p.chromaDenoiseSigma, 0.068f + 0.034f * extremeT);
        p.shadowChromaSigma = std::max(p.shadowChromaSigma, 0.115f + 0.065f * extremeT);
    }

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

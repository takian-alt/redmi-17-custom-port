#include "finish_isp.h"
#include "streaming_align_merge.h"
#include "vulkan_finish.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace r17isp {

namespace {

constexpr int32_t kStripRows = 128;
constexpr int32_t kHaloRows = 16;
constexpr int32_t kDemosaicPad = 4; // Extra rows around strip for 3x3 hot-pixel + RCD demosaic

inline int32_t mirrorIdx(int32_t idx, int32_t size) {
    if (size <= 1) return 0;
    if (idx < 0) idx = -idx;
    if (idx >= size) {
        const int32_t period = 2 * (size - 1);
        idx %= period;
        if (idx >= size) idx = period - idx;
    }
    return idx;
}

inline float clamp01(float v) {
    return std::clamp(v, 0.f, 1.f);
}

inline float smoothstep(float edge0, float edge1, float x) {
    const float t = clamp01((x - edge0) / std::max(1e-5f, edge1 - edge0));
    return t * t * (3.f - 2.f * t);
}

// Fast monotonic exp(-x) for x >= 0 (cuts CPU À-Trous denoise time ~3x vs libm std::exp).
inline float fastExpNeg(float x) {
    if (x >= 8.0f) return 0.f;
    const float x2 = x * x;
    return 1.f / (1.f + x + 0.48f * x2 + 0.235f * x2 * x);
}

inline float linearToSrgb(float v) {
    v = clamp01(v);
    if (v <= 0.0031308f) return v * 12.92f;
    return 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
}

inline float linearToSrgbDeriv(float v) {
    v = std::max(0.f, v);
    if (v <= 0.0031308f) return 12.92f;
    return (1.055f / 2.4f) * std::pow(std::min(v, 1.f), (1.f / 2.4f) - 1.f);
}

// Bilinearly samples Camera2 STATISTICS_LENS_SHADING_CORRECTION_MAP for Bayer color c (0=R,1=G0,2=G1,3=B).
inline float sampleLscGain(const LensShadingMap& lsc, int32_t x, int32_t y, int32_t w, int32_t h, int colorIdx) {
    if (!lsc.valid()) return 1.f;
    const float fx = (w > 1) ? (static_cast<float>(x) / static_cast<float>(w - 1)) * static_cast<float>(lsc.cols - 1) : 0.f;
    const float fy = (h > 1) ? (static_cast<float>(y) / static_cast<float>(h - 1)) * static_cast<float>(lsc.rows - 1) : 0.f;
    const int32_t x0 = std::clamp(static_cast<int32_t>(fx), 0, lsc.cols - 1);
    const int32_t y0 = std::clamp(static_cast<int32_t>(fy), 0, lsc.rows - 1);
    const int32_t x1 = std::min(x0 + 1, lsc.cols - 1);
    const int32_t y1 = std::min(y0 + 1, lsc.rows - 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const size_t stride = static_cast<size_t>(lsc.cols) * 4u;
    const float g00 = lsc.gains[static_cast<size_t>(y0) * stride + static_cast<size_t>(x0) * 4u + colorIdx];
    const float g10 = lsc.gains[static_cast<size_t>(y0) * stride + static_cast<size_t>(x1) * 4u + colorIdx];
    const float g01 = lsc.gains[static_cast<size_t>(y1) * stride + static_cast<size_t>(x0) * 4u + colorIdx];
    const float g11 = lsc.gains[static_cast<size_t>(y1) * stride + static_cast<size_t>(x1) * 4u + colorIdx];
    const float top = g00 + (g10 - g00) * tx;
    const float bot = g01 + (g11 - g01) * tx;
    return std::clamp(top + (bot - top) * ty, 0.5f, 4.0f);
}

inline float normPixelLinear(const uint16_t* bayer,
                             int32_t w, int32_t h,
                             int32_t x, int32_t y,
                             const FrameMetadata& meta,
                             const float invRange[4]) {
    const int32_t mx = mirrorIdx(x, w);
    const int32_t my = mirrorIdx(y, h);
    const int siteIdx = ((my & 1) << 1) | (mx & 1);
    const float raw = static_cast<float>(bayer[static_cast<size_t>(my) * w + mx]);
    return std::max(0.f, (raw - meta.blackLevel[siteIdx]) * invRange[siteIdx]);
}

inline float normWhiteBalancedLscPixel(const uint16_t* bayer,
                                       int32_t w, int32_t h,
                                       int32_t x, int32_t y,
                                       const FrameMetadata& meta,
                                       const float wbEffective[4],
                                       const float invRange[4]) {
    const int32_t mx = mirrorIdx(x, w);
    const int32_t my = mirrorIdx(y, h);
    const int siteIdx = ((my & 1) << 1) | (mx & 1);
    const int colorIdx = bayerColorIndex(meta.cfa, mx, my);
    const float raw = static_cast<float>(bayer[static_cast<size_t>(my) * w + mx]);
    const float norm = std::max(0.f, (raw - meta.blackLevel[siteIdx]) * invRange[siteIdx]);
    const float lsc = sampleLscGain(meta.lsc, mx, my, w, h, colorIdx);
    return norm * lsc * wbEffective[colorIdx];
}

inline void rgbToYuv(float r, float g, float b, float& y, float& u, float& v) {
    y =  0.2990f * r + 0.5870f * g + 0.1140f * b;
    u = -0.1687f * r - 0.3313f * g + 0.5000f * b;
    v =  0.5000f * r - 0.4187f * g - 0.0813f * b;
}

inline void yuvToRgb(float y, float u, float v, float& r, float& g, float& b) {
    r = y + 1.4020f * v;
    g = y - 0.3441f * u - 0.7141f * v;
    b = y + 1.7720f * u;
}

// Returns HSV hue in [0, 360) degrees and saturation [0, 1] for clamped sRGB (r,g,b).
inline void rgbToHueSat(float r, float g, float b, float& hueDeg, float& sat) {
    const float mx = std::max({r, g, b});
    const float mn = std::min({r, g, b});
    const float d = mx - mn;
    if (d < 1e-4f || mx < 1e-4f) {
        hueDeg = 0.f;
        sat = 0.f;
        return;
    }
    sat = d / mx;
    float h = 0.f;
    if (mx == r) {
        h = (g - b) / d;
        if (h < 0.f) h += 6.f;
    } else if (mx == g) {
        h = (b - r) / d + 2.f;
    } else {
        h = (r - g) / d + 4.f;
    }
    hueDeg = h * 60.f;
}

// Smooth [0, 1] mask for the warm/orange skin hue band (~15°-40° in HSV),
// softly feathered on [10°-15°] and [40°-48°] to avoid banding.
inline float orangeSkinBandWeight(float r, float g, float b) {
    float hue = 0.f, sat = 0.f;
    rgbToHueSat(clamp01(r), clamp01(g), clamp01(b), hue, sat);
    if (sat < 0.08f) return 0.f;
    const float up = clamp01((hue - 10.f) / 5.f);
    const float dn = clamp01((48.f - hue) / 8.f);
    const float satGate = clamp01((sat - 0.08f) / 0.14f);
    return up * dn * satGate;
}

// Outdoor nature safeguard: caps radioactive/neon yellow-green foliage saturation (75°-140° HSV).
inline float foliageSaturationTrim(float r, float g, float b) {
    float hue = 0.f, sat = 0.f;
    rgbToHueSat(clamp01(r), clamp01(g), clamp01(b), hue, sat);
    if (sat < 0.42f) return 1.f;
    const float up = clamp01((hue - 68.f) / 10.f);
    const float dn = clamp01((148.f - hue) / 12.f);
    const float w = up * dn * clamp01((sat - 0.42f) / 0.25f);
    return 1.f - 0.14f * w;
}

// Outdoor sky safeguard: prevents bright blue skies from drifting cyan/teal in highlights.
inline void clampSkyCyanDrift(float& r, float& g, float& b, float luma) {
    if (luma < 0.55f || b <= r || b <= 0.45f) return;
    float hue = 0.f, sat = 0.f;
    rgbToHueSat(clamp01(r), clamp01(g), clamp01(b), hue, sat);
    if (hue >= 182.f && hue <= 222.f && sat > 0.12f) {
        const float w = clamp01((luma - 0.55f) / 0.30f) *
                        clamp01((hue - 182.f) / 10.f) *
                        clamp01((222.f - hue) / 10.f);
        // Pull excess green slightly back down toward neutral-blue so sky stays rich sky-blue, not cyan.
        const float gTarget = g - (g - r) * (0.28f * w);
        g = std::max(r, gTarget);
    }
}

// Exact perceptual OkLab conversion from sRGB [0,1] for uniform skin-tone & hue masking across all complexions.
inline void srgbToOklab(float r, float g, float b, float& L, float& a, float& bLab) {
    auto toLin = [](float c) -> float {
        c = clamp01(c);
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    const float rl = toLin(r), gl = toLin(g), bl = toLin(b);
    const float l = 0.4122214708f * rl + 0.5363325363f * gl + 0.0514459929f * bl;
    const float m = 0.2119034982f * rl + 0.6806995451f * gl + 0.1073969566f * bl;
    const float s = 0.0883024619f * rl + 0.2817188376f * gl + 0.6299787005f * bl;
    const float l_ = std::cbrt(std::max(0.f, l));
    const float m_ = std::cbrt(std::max(0.f, m));
    const float s_ = std::cbrt(std::max(0.f, s));
    L    = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    a    = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    bLab = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

// Smooth complexion-inclusive OkLab skin-tone detector calibrated across Monk Skin Tones 1-10
// (fair, olive, South Asian, and deep skin in indoor shade). Returns [0, 1].
inline float estimateSkinMask(float yS, float uS, float vS) {
    // Fast pre-reject in YCbCr before OkLab cube roots.
    if (uS > 0.02f || vS < 0.01f || yS < 0.06f || yS > 0.96f) return 0.f;
    float r = 0.f, g = 0.f, b = 0.f;
    yuvToRgb(yS, uS, vS, r, g, b);
    float L = 0.f, a = 0.f, bLab = 0.f;
    srgbToOklab(r, g, b, L, a, bLab);
    const float chroma = std::sqrt(a * a + bLab * bLab);
    if (chroma < 0.025f || chroma > 0.24f) return 0.f;
    const float hue = std::atan2(bLab, a); // radians: skin sits ~0.40..1.05 (~23..60 deg)
    const float hueDist = (hue - 0.72f) / 0.34f;
    const float chromaDist = (chroma - 0.095f) / 0.085f;
    const float d2 = hueDist * hueDist * 1.15f + chromaDist * chromaDist * 0.75f;
    if (d2 >= 2.6f) return 0.f;
    const float chromaWeight = std::exp(-d2);
    // Extended shadow ramp protects deep skin tones in indoor shade down to L=0.14.
    const float lumaWeight = clamp01((L - 0.14f) / 0.14f) * clamp01((0.94f - L) / 0.12f);
    return clamp01(chromaWeight * lumaWeight);
}

void boxMeanGrid(const std::vector<float>& src, int32_t gw, int32_t gh, int32_t r,
                 std::vector<float>& tmp, std::vector<float>& dst) {
    tmp.resize(static_cast<size_t>(gw) * gh);
    dst.resize(static_cast<size_t>(gw) * gh);
    const float inv = 1.f / static_cast<float>(2 * r + 1);
    for (int32_t y = 0; y < gh; ++y) {
        const float* row = src.data() + static_cast<size_t>(y) * gw;
        float* out = tmp.data() + static_cast<size_t>(y) * gw;
        for (int32_t x = 0; x < gw; ++x) {
            float acc = 0.f;
            for (int32_t i = -r; i <= r; ++i) acc += row[std::clamp(x + i, 0, gw - 1)];
            out[x] = acc * inv;
        }
    }
    for (int32_t y = 0; y < gh; ++y) {
        float* out = dst.data() + static_cast<size_t>(y) * gw;
        for (int32_t x = 0; x < gw; ++x) {
            float acc = 0.f;
            for (int32_t i = -r; i <= r; ++i) {
                acc += tmp[static_cast<size_t>(std::clamp(y + i, 0, gh - 1)) * gw + x];
            }
            out[x] = acc * inv;
        }
    }
}

// Fast edge-preserving self-guided filter (He et al. 2013) on 8x-downsampled log2 luma.
// Eliminates doorway/window haloing in HDR+ and backlit selfie scenes!
void fastGuidedFilterLogLuma(const std::vector<float>& guide, int32_t gw, int32_t gh,
                             int32_t r, float eps, std::vector<float>& outBase) {
    const size_t n = static_cast<size_t>(gw) * gh;
    std::vector<float> tmp, meanI, meanII, ii(n), a(n), b(n), meanA, meanB;
    for (size_t i = 0; i < n; ++i) ii[i] = guide[i] * guide[i];
    boxMeanGrid(guide, gw, gh, r, tmp, meanI);
    boxMeanGrid(ii, gw, gh, r, tmp, meanII);

    for (size_t i = 0; i < n; ++i) {
        const float varI = std::max(0.f, meanII[i] - meanI[i] * meanI[i]);
        a[i] = varI / (varI + eps);
        b[i] = meanI[i] - a[i] * meanI[i];
    }
    boxMeanGrid(a, gw, gh, r, tmp, meanA);
    boxMeanGrid(b, gw, gh, r, tmp, meanB);
    outBase.resize(n);
    for (size_t i = 0; i < n; ++i) {
        outBase[i] = meanA[i] * guide[i] + meanB[i];
    }
}

struct ToneStats {
    int32_t gw = 0;
    int32_t gh = 0;
    float blackAnchor = 0.f;
    float whiteScale = 1.f;
    float wbNudgeR = 1.f;
    float wbNudgeG = 1.f;
    float wbNudgeB = 1.f;
    std::vector<float> gainMap;
};

/**
 * Computes 8x-downsampled edge-preserving Guided Filter LTM gain map, percentile black anchor,
 * adaptive white-point headroom stretch, and gentle neutral-patch AWB guard.
 */
ToneStats buildToneStatsAndGainMap(const uint16_t* bayer,
                                   const FrameMetadata& meta,
                                   const float wbEffective[4],
                                   const float invRange[4],
                                   const ProfileParams& params,
                                   CaptureMode mode) {
    ToneStats ts;
    ts.gw = std::max(8, (meta.width + 7) / 8);
    ts.gh = std::max(8, (meta.height + 7) / 8);
    const size_t n = static_cast<size_t>(ts.gw) * ts.gh;

    std::vector<float> luma(n);
    std::vector<float> logLuma(n);
    std::vector<float> sortedLuma;
    sortedLuma.reserve(n);
    double sumLogLuma = 0.0;

    double neutR = 0.0, neutG = 0.0, neutB = 0.0;
    int64_t neutCount = 0;
    double roomLogSum = 0.0;
    int64_t roomLogCount = 0;

    for (int32_t gy = 0; gy < ts.gh; ++gy) {
        const int32_t sy = std::min(meta.height - 2, gy * 8) & ~1;
        for (int32_t gx = 0; gx < ts.gw; ++gx) {
            const int32_t sx = std::min(meta.width - 2, gx * 8) & ~1;
            float r = 0.f, gSum = 0.f, b = 0.f;
            float maxRawNorm = 0.f;
            int gCnt = 0;
            for (int32_t dy = 0; dy < 2; ++dy) {
                for (int32_t dx = 0; dx < 2; ++dx) {
                    const float rn = normPixelLinear(bayer, meta.width, meta.height, sx + dx, sy + dy, meta, invRange);
                    maxRawNorm = std::max(maxRawNorm, rn);
                    const int c = bayerColorIndex(meta.cfa, sx + dx, sy + dy);
                    const float lsc = sampleLscGain(meta.lsc, sx + dx, sy + dy, meta.width, meta.height, c);
                    const float hlStart = meta.highlightGuard ? 0.85f : 0.94f;
                    const float hlSpan = meta.highlightGuard ? 0.11f : 0.05f;
                    const float hlBlend = clamp01((rn - hlStart) / hlSpan);
                    const float gWb = wbEffective[c] + (1.f - wbEffective[c]) * hlBlend;
                    const float v = rn * lsc * gWb;
                    if (c == 0) r = v;
                    else if (c == 3) b = v;
                    else { gSum += v; ++gCnt; }
                }
            }
            const float g = (gCnt > 0) ? gSum / static_cast<float>(gCnt) : 0.f;
            const float linR = std::max(0.f, meta.ccm[0] * r + meta.ccm[1] * g + meta.ccm[2] * b);
            const float linG = std::max(0.f, meta.ccm[3] * r + meta.ccm[4] * g + meta.ccm[5] * b);
            const float linB = std::max(0.f, meta.ccm[6] * r + meta.ccm[7] * g + meta.ccm[8] * b);
            const float Y = std::max(1e-5f, 0.2126f * linR + 0.7152f * linG + 0.0722f * linB);

            if (maxRawNorm < 0.82f && Y > 0.14f && Y < 0.78f) {
                const float maxC = std::max({linR, linG, linB});
                const float minC = std::min({linR, linG, linB});
                const float chroma = (maxC - minC) / std::max(1e-4f, maxC);
                if (chroma < 0.28f) {
                    neutR += linR;
                    neutG += linG;
                    neutB += linB;
                    ++neutCount;
                }
            }

            const size_t idx = static_cast<size_t>(gy) * ts.gw + gx;
            luma[idx] = Y;
            sortedLuma.push_back(Y);
            const float ll = std::log2(Y + 1e-4f);
            logLuma[idx] = ll;
            sumLogLuma += ll;
            // Exclude clipped/bright windows from room/face exposure metering!
            if (maxRawNorm < 0.80f) {
                roomLogSum += ll;
                ++roomLogCount;
            }
        }
    }

    std::sort(sortedLuma.begin(), sortedLuma.end());
    const float pBlack = sortedLuma[static_cast<size_t>(params.blackPercentile * (n - 1))];
    const float pWhite = sortedLuma[static_cast<size_t>(0.992f * (n - 1))];
    const float pAnchorHi = sortedLuma[static_cast<size_t>(0.920f * (n - 1))];

    const bool isNight = (mode == CaptureMode::NIGHT);
    if (pWhite - pBlack > (isNight ? 0.04f : 0.10f)) {
        // Stronger black-point anchoring (cuts front-lens glare & backlit haze cleanly;
        // in NIGHT mode pins bottom ~2.5% cleanly toward deep neutral black/navy).
        const float excess = std::max(0.f, pBlack - params.blackFloorTarget);
        if (meta.isFront) {
            // Always compute linear-domain adaptive veiling-glare anchor so a tiny non-zero
            // AutoSceneController dehazeBlackShift (0.004-0.006) never disables glare removal!
            const float backlightRatio = clamp01((pWhite - pBlack - 0.35f) / 0.50f);
            const float anchorStrength = 0.92f + 0.06f * backlightRatio;
            const float maxAnchor = 0.11f + 0.05f * backlightRatio;
            const float builtInAnchor = std::min(excess * anchorStrength, maxAnchor);
            const float autoFloor = std::clamp(meta.dehazeBlackShift, 0.f, 0.025f);
            ts.blackAnchor = std::max(builtInAnchor, autoFloor);
        } else if (isNight) {
            ts.blackAnchor = std::min(excess * 0.96f, 0.095f);
        } else {
            // Rear camera HDR+: keep proven black-point anchor intact (DO NOT REGRESS backlit rooms!).
            ts.blackAnchor = std::min(excess * 0.88f, 0.085f);
        }
        ts.whiteScale = 1.f / std::max(0.45f, 1.f - ts.blackAnchor);

        if (neutCount >= static_cast<int64_t>(n / 12) && neutG > 1e-3) {
            const float avgR = static_cast<float>(neutR / neutCount);
            const float avgG = static_cast<float>(neutG / neutCount);
            const float avgB = static_cast<float>(neutB / neutCount);
            // Mixed-lighting AWB guard + bounded off-Planckian Duv green/magenta tint neutralizer.
            const float awbGain = meta.hasFace ? 0.42f : 0.72f;
            const float maxSwing = meta.hasFace ? 0.07f : 0.12f;
            const float rawNudgeR = std::clamp(avgG / std::max(1e-4f, avgR), 0.85f, 1.18f);
            const float rawNudgeB = std::clamp(avgG / std::max(1e-4f, avgB), 0.85f, 1.18f);
            ts.wbNudgeR = std::clamp(1.f + (rawNudgeR - 1.f) * awbGain, 1.f - maxSwing, 1.f + maxSwing);
            ts.wbNudgeB = std::clamp(1.f + (rawNudgeB - 1.f) * awbGain, 1.f - maxSwing, 1.f + maxSwing);

            const float avgRB = 0.5f * (avgR * ts.wbNudgeR + avgB * ts.wbNudgeB);
            const float rawDuvG = std::clamp(avgRB / std::max(1e-4f, avgG), 0.92f, 1.08f);
            const float duvStrength = meta.hasFace ? 0.30f : 0.45f;
            const float duvMax = meta.hasFace ? 0.030f : 0.045f;
            ts.wbNudgeG = std::clamp(1.f + (rawDuvG - 1.f) * duvStrength, 1.f - duvMax, 1.f + duvMax);
        }
    }

    const float maxAe = isNight ? 5.2f : (meta.isFront ? 5.0f : 3.8f);
    const float maxGain = isNight ? 6.0f : (meta.isFront ? 6.4f : 5.2f);
    const double effLogMean = (roomLogCount >= static_cast<int64_t>(n / 4))
        ? (roomLogSum / static_cast<double>(roomLogCount))
        : (sumLogLuma / static_cast<double>(n));
    const float geomMean = std::max(
        isNight ? 0.012f : 0.015f,
        std::pow(2.f, static_cast<float>(effLogMean)) - ts.blackAnchor);

    float baseGain = 1.0f;
    if (meta.autoLighting) {
        const float autoExposure = std::clamp(params.targetMidLuma / geomMean, 0.75f, maxAe);
        // Use p92 (not p99.2!) so a small bright window never drags down an entire indoor room or face!
        const float safeHiMax = std::max(0.02f, (pAnchorHi - ts.blackAnchor) * ts.whiteScale);
        const float highlightCap = (safeHiMax > 0.15f) ? std::max(1.05f, 1.65f / safeHiMax) : maxAe;
        baseGain = std::min(autoExposure, highlightCap);
    } else {
        baseGain = 1.05f;
    }

    // 3-Level Laplacian Pyramid Local Tone Mapping (on 8x log-luma grid — <2 MiB transient RAM):
    // Decouples macro illumination (shaded courtyards vs sunlit towers, bare LED bulbs vs faces)
    // from mid-scale contrast and fine edges/projector text with zero haloing!
    std::vector<float> baseFine, baseCoarse;
    fastGuidedFilterLogLuma(logLuma, ts.gw, ts.gh, 3, 0.14f, baseFine);
    fastGuidedFilterLogLuma(logLuma, ts.gw, ts.gh, 8, 0.35f, baseCoarse);
    std::vector<float> baseLog(n);
    for (size_t i = 0; i < n; ++i) {
        baseLog[i] = 0.55f * baseFine[i] + 0.45f * baseCoarse[i];
    }

    // Build 3-level Gaussian pyramid (l0 -> l1 -> l2) from edge-preserving log-luma.
    auto downsample2 = [](const std::vector<float>& src, int32_t sw, int32_t sh,
                          std::vector<float>& dst, int32_t& dw, int32_t& dh) {
        dw = std::max(2, (sw + 1) / 2);
        dh = std::max(2, (sh + 1) / 2);
        dst.resize(static_cast<size_t>(dw) * dh);
        for (int32_t y = 0; y < dh; ++y) {
            const int32_t sy = std::min(sh - 1, y * 2);
            const int32_t sym = std::max(0, sy - 1);
            const int32_t syp = std::min(sh - 1, sy + 1);
            for (int32_t x = 0; x < dw; ++x) {
                const int32_t sx = std::min(sw - 1, x * 2);
                const int32_t sxm = std::max(0, sx - 1);
                const int32_t sxp = std::min(sw - 1, sx + 1);
                const float r0 = 0.25f * src[static_cast<size_t>(sym) * sw + sxm] +
                                 0.50f * src[static_cast<size_t>(sym) * sw + sx] +
                                 0.25f * src[static_cast<size_t>(sym) * sw + sxp];
                const float r1 = 0.25f * src[static_cast<size_t>(sy) * sw + sxm] +
                                 0.50f * src[static_cast<size_t>(sy) * sw + sx] +
                                 0.25f * src[static_cast<size_t>(sy) * sw + sxp];
                const float r2 = 0.25f * src[static_cast<size_t>(syp) * sw + sxm] +
                                 0.50f * src[static_cast<size_t>(syp) * sw + sx] +
                                 0.25f * src[static_cast<size_t>(syp) * sw + sxp];
                dst[static_cast<size_t>(y) * dw + x] = 0.25f * r0 + 0.50f * r1 + 0.25f * r2;
            }
        }
    };
    auto upsampleBilinear = [](const std::vector<float>& src, int32_t sw, int32_t sh,
                               int32_t dw, int32_t dh, std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(dw) * dh);
        const float sxScale = static_cast<float>(std::max(1, sw - 1)) / static_cast<float>(std::max(1, dw - 1));
        const float syScale = static_cast<float>(std::max(1, sh - 1)) / static_cast<float>(std::max(1, dh - 1));
        for (int32_t y = 0; y < dh; ++y) {
            const float fy = std::clamp(y * syScale, 0.f, static_cast<float>(sh - 1));
            const int32_t y0 = static_cast<int32_t>(fy);
            const int32_t y1 = std::min(y0 + 1, sh - 1);
            const float ty = fy - y0;
            for (int32_t x = 0; x < dw; ++x) {
                const float fx = std::clamp(x * sxScale, 0.f, static_cast<float>(sw - 1));
                const int32_t x0 = static_cast<int32_t>(fx);
                const int32_t x1 = std::min(x0 + 1, sw - 1);
                const float tx = fx - x0;
                const float v00 = src[static_cast<size_t>(y0) * sw + x0];
                const float v10 = src[static_cast<size_t>(y0) * sw + x1];
                const float v01 = src[static_cast<size_t>(y1) * sw + x0];
                const float v11 = src[static_cast<size_t>(y1) * sw + x1];
                const float t0 = v00 + (v10 - v00) * tx;
                const float t1 = v01 + (v11 - v01) * tx;
                dst[static_cast<size_t>(y) * dw + x] = t0 + (t1 - t0) * ty;
            }
        }
    };

    int32_t w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    std::vector<float> pyr1, pyr2, up2To1, up1To0;
    downsample2(baseLog, ts.gw, ts.gh, pyr1, w1, h1);
    downsample2(pyr1, w1, h1, pyr2, w2, h2);
    upsampleBilinear(pyr2, w2, h2, w1, h1, up2To1);
    upsampleBilinear(pyr1, w1, h1, ts.gw, ts.gh, up1To0);

    // High-DR macro shadow lift on coarse Laplacian level 2 (active ONLY when scene DR is high & NOT NIGHT).
    const bool isHighDrScene = (!isNight && meta.autoLighting && (pWhite - pBlack) > 0.45f);
    std::vector<float> l2Delta(pyr2.size(), 0.f);
    if (isHighDrScene) {
        const float drStrength = clamp01(((pWhite - pBlack) - 0.45f) / 0.40f);
        // Rear high-DR courtyards get up to +0.55 EV macro lift; taper to 0 on high-ISO front dark jackets
        // so verified v0.8.3 clean-black front selfies (234241) never gain extra shadow noise!
        const float isoTaper = meta.isFront ? (1.f - clamp01((static_cast<float>(meta.iso) - 350.f) / 350.f)) : 1.f;
        const float maxEvLift = 0.55f * drStrength * isoTaper;
        for (size_t i = 0; i < pyr2.size(); ++i) {
            const float macroY = std::max(1e-4f, (std::pow(2.f, pyr2[i]) - ts.blackAnchor) * ts.whiteScale);
            const float expMacroY = macroY * baseGain;
            // Lift genuinely shaded macro regions (courtyards/faces under glare) without lifting sky/lights.
            const float shadowW = clamp01((0.22f - expMacroY) / 0.16f) * clamp01((macroY - 0.012f) / 0.04f);
            l2Delta[i] = maxEvLift * shadowW;
        }
    }
    std::vector<float> l1DeltaUp, l0DeltaUp;
    upsampleBilinear(l2Delta, w2, h2, w1, h1, l1DeltaUp);
    upsampleBilinear(l1DeltaUp, w1, h1, ts.gw, ts.gh, l0DeltaUp);

    ts.gainMap.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const float localY = std::max(1e-4f, (std::pow(2.f, baseLog[i]) - ts.blackAnchor) * ts.whiteScale);
        const float expY = localY * baseGain;

        const float shadowLift = meta.autoLighting ? params.shadowLiftStrength : 0.f;
        const float shadowMask = clamp01((0.38f - expY) / 0.30f) * clamp01((localY - 0.005f) / 0.032f);
        const float lift = 1.f + shadowLift * shadowMask;

        // Compress ONLY bright window/sky regions locally while keeping indoor rooms & shaded grounds bright.
        const float hiComp = (expY > params.highlightKnee)
            ? (1.f / (1.f + (expY - params.highlightKnee) * 0.65f))
            : 1.f;

        // Edge-stopped macro Laplacian gain boost (preserves unperturbed fine band lap0 = baseLog - up1To0!).
        const float lap0 = baseLog[i] - up1To0[i];
        const float detailProtect = 1.f - 0.5f * clamp01(std::abs(lap0) / 0.45f);
        const float macroMul = (isHighDrScene && l0DeltaUp[i] > 0.001f)
            ? std::pow(2.f, l0DeltaUp[i] * detailProtect)
            : 1.f;

        ts.gainMap[i] = std::clamp(baseGain * lift * hiComp * macroMul, 0.45f, maxGain);
    }

    // Minimal r=1 blend avoids quantization banding without softening projector/edge transitions.
    std::vector<float> tmp, smoothed;
    boxMeanGrid(ts.gainMap, ts.gw, ts.gh, 1, tmp, smoothed);
    for (size_t i = 0; i < n; ++i) {
        ts.gainMap[i] = 0.55f * ts.gainMap[i] + 0.45f * smoothed[i];
    }

    // Edge-aware backlit face lift (BOTH front & rear lenses):
    // Modulates the elliptical feather by log-luminance similarity against the face's baseLog
    // so lift stops cleanly at hair/cheek/sky boundaries (eliminates bright oval sky halos!).
    if (meta.hasFace) {
        const float fx0 = std::clamp(meta.faceRect[0], 0.f, 1.f);
        const float fy0 = std::clamp(meta.faceRect[1], 0.f, 1.f);
        const float fx1 = std::clamp(meta.faceRect[2], 0.f, 1.f);
        const float fy1 = std::clamp(meta.faceRect[3], 0.f, 1.f);
        const float fcx = 0.5f * (fx0 + fx1);
        const float fcy = 0.5f * (fy0 + fy1);
        const float frx = 0.5f * (fx1 - fx0);
        const float fry = 0.5f * (fy1 - fy0);
        if (frx > 0.03f && fry > 0.03f) {
            double faceSum = 0.0, faceLogSum = 0.0, bgSum = 0.0;
            int64_t faceCnt = 0, bgCnt = 0;
            for (int32_t gy = 0; gy < ts.gh; ++gy) {
                const float ny = static_cast<float>(gy) / static_cast<float>(std::max(1, ts.gh - 1));
                for (int32_t gx = 0; gx < ts.gw; ++gx) {
                    const float nx = static_cast<float>(gx) / static_cast<float>(std::max(1, ts.gw - 1));
                    const float dx = (nx - fcx) / frx;
                    const float dy = (ny - fcy) / fry;
                    const float d2 = dx * dx + dy * dy;
                    const size_t idx = static_cast<size_t>(gy) * ts.gw + gx;
                    const float yVal = luma[idx];
                    if (d2 <= 1.0f) {
                        faceSum += yVal;
                        faceLogSum += baseLog[idx];
                        ++faceCnt;
                    } else if (d2 > 2.25f) {
                        bgSum += yVal;
                        ++bgCnt;
                    }
                }
            }
            if (faceCnt > 4 && bgCnt > 16) {
                const float faceMean = static_cast<float>(faceSum / faceCnt);
                const float faceLogMean = static_cast<float>(faceLogSum / faceCnt);
                const float bgMean = static_cast<float>(bgSum / bgCnt);
                const float ratio = bgMean / std::max(0.01f, faceMean);
                const bool isLowLightFace = (meta.iso >= 350);
                if (ratio > 1.35f || isLowLightFace) {
                    const float tBacklit = clamp01((ratio - 1.35f) / 1.40f);
                    const float tLowLight = clamp01((static_cast<float>(meta.iso) - 350.f) / 850.f);
                    const float faceEv = (meta.isFront ? 0.10f : 0.08f) +
                                         0.10f * tBacklit +
                                         (meta.isFront ? 0.15f : 0.10f) * tLowLight;
                    const float faceMul = std::pow(2.f, faceEv);
                    for (int32_t gy = 0; gy < ts.gh; ++gy) {
                        const float ny = static_cast<float>(gy) / static_cast<float>(std::max(1, ts.gh - 1));
                        for (int32_t gx = 0; gx < ts.gw; ++gx) {
                            const float nx = static_cast<float>(gx) / static_cast<float>(std::max(1, ts.gw - 1));
                            const float dx = (nx - fcx) / (frx * 1.45f);
                            const float dy = (ny - fcy) / (fry * 1.45f);
                            const float r = std::sqrt(dx * dx + dy * dy);
                            if (r < 1.0f) {
                                const size_t idx = static_cast<size_t>(gy) * ts.gw + gx;
                                const float geomW = 0.5f * (1.f + std::cos(r * 3.14159265f));
                                const float dLog = baseLog[idx] - faceLogMean;
                                // Edge-aware gate stops lift sharply at bright sky/window edges!
                                const float edgeGate = fastExpNeg(dLog * dLog * 1.45f);
                                const float skyVeto = 1.f - smoothstep(faceMean * 1.75f, faceMean * 2.55f, luma[idx]);
                                const float w = geomW * edgeGate * skyVeto;
                                ts.gainMap[idx] = std::clamp(ts.gainMap[idx] * (1.f + (faceMul - 1.f) * w), 0.45f, maxGain);
                            }
                        }
                    }
                }
            }
        }
    }
    return ts;
}

inline float sampleBilinear(const std::vector<float>& grid, int32_t gw, int32_t gh, float fx, float fy) {
    const float x = std::clamp(fx, 0.f, static_cast<float>(gw - 1));
    const float y = std::clamp(fy, 0.f, static_cast<float>(gh - 1));
    const int32_t x0 = static_cast<int32_t>(x);
    const int32_t y0 = static_cast<int32_t>(y);
    const int32_t x1 = std::min(x0 + 1, gw - 1);
    const int32_t y1 = std::min(y0 + 1, gh - 1);
    const float tx = x - x0;
    const float ty = y - y0;
    const float v00 = grid[static_cast<size_t>(y0) * gw + x0];
    const float v10 = grid[static_cast<size_t>(y0) * gw + x1];
    const float v01 = grid[static_cast<size_t>(y1) * gw + x0];
    const float v11 = grid[static_cast<size_t>(y1) * gw + x1];
    const float v0 = v00 + (v10 - v00) * tx;
    const float v1 = v01 + (v11 - v01) * tx;
    return v0 + (v1 - v0) * ty;
}

inline float applyHighlightShoulder(float v, float knee) {
    if (v <= knee) return std::max(0.f, v);
    const float over = v - knee;
    const float span = std::max(0.05f, 1.f - knee);
    return knee + span * (over / (over + span * 1.15f));
}

inline float applyRichContrastCurve(float srgbVal, float strength) {
    const float v = clamp01(srgbVal);
    const float s = v * v * (3.f - 2.f * v);
    const float blend = std::clamp((strength - 1.0f) * 1.25f, 0.f, 0.78f);
    return clamp01(v + (s - v) * blend);
}

inline float applyRichContrastDeriv(float srgbVal, float strength) {
    const float v = clamp01(srgbVal);
    const float ds = 6.f * v * (1.f - v);
    const float blend = std::clamp((strength - 1.0f) * 1.25f, 0.f, 0.78f);
    return std::max(0.25f, 1.f + (ds - 1.f) * blend);
}

inline float median9(float a[9]) {
    auto sw = [&](int i, int j) { if (a[i] > a[j]) std::swap(a[i], a[j]); };
    sw(1, 2); sw(4, 5); sw(7, 8);
    sw(0, 1); sw(3, 4); sw(6, 7);
    sw(1, 2); sw(4, 5); sw(7, 8);
    sw(0, 3); sw(5, 8); sw(4, 7);
    sw(3, 6); sw(1, 4); sw(2, 5);
    sw(4, 7); sw(4, 2); sw(6, 4);
    sw(4, 2);
    return a[4];
}

VulkanYuvBackend& sharedVulkanBackend() {
    static VulkanYuvBackend backend;
    return backend;
}

} // namespace

bool runFinishIsp(const uint16_t* mergedBayer,
                  const FrameMetadata& meta,
                  ColorProfile profile,
                  CaptureMode mode,
                  uint8_t* outRgbInterleaved,
                  uint8_t* outGainmapOrNull,
                  int32_t gainmapWidth,
                  int32_t gainmapHeight,
                  BurstStats& stats,
                  const Lut3D* lutOrNull) {
    if (!mergedBayer || !outRgbInterleaved || meta.width < 16 || meta.height < 16) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const float effMergedFrames = std::max(1.f, 1.f + stats.avgTileWeight * static_cast<float>(std::max(0, stats.framesAccepted - 1)));
    const float mergedNoiseFactor = 1.f / std::sqrt(effMergedFrames);
    ProfileParams params = getProfileParams(profile, mode, meta.iso, meta.isFront, effMergedFrames);
    // Optional Auto Rich-vs-Natural portrait blend (0.0 = bit-for-bit identical baseline!).
    const float natB = std::clamp(meta.naturalBlend, 0.f, 1.f);
    if (natB > 0.001f) {
        params.contrastStrength = std::max(1.26f, params.contrastStrength - 0.08f * natB);
        params.saturation = std::max(1.02f, params.saturation - 0.04f * natB);
        params.highlightKnee = std::min(0.88f, params.highlightKnee + 0.03f * natB);
    }
    if (meta.detailPreset == 0) { // Soft / natural
        params.sharpenStrength *= 0.80f;
        params.clarityStrength *= 0.78f;
        params.lumaDenoiseStrength *= 1.25f;
    } else if (meta.detailPreset == 2) { // Crisp
        params.sharpenStrength *= 1.18f;
        params.clarityStrength *= 1.18f;
        params.lumaDenoiseStrength *= 0.82f;
    }
    const NoiseModel noise = effectiveNoiseModel(meta);
    const int32_t w = meta.width;
    const int32_t h = meta.height;

    stats.lscApplied = meta.lsc.valid();
    stats.noiseProfileFromHal = noise.fromHal;
    stats.hotPixelsFixed = 0;
    stats.usedVulkanGpu = false;

    float invRange[4];
    for (int i = 0; i < 4; ++i) {
        invRange[i] = 1.f / std::max(1.f, meta.whiteLevel - meta.blackLevel[i]);
    }

    const float wbEffective[4] = {
        meta.wbGains[0] * params.wbBiasR,
        meta.wbGains[1] * params.wbBiasG,
        meta.wbGains[2] * params.wbBiasG,
        meta.wbGains[3] * params.wbBiasB,
    };

    // Average linear shot/read noise coefficients weighted by luminance.
    const float sLumaLin = 0.2126f * noise.s[0] + 0.3576f * noise.s[1] + 0.3576f * noise.s[2] + 0.0722f * noise.s[3];
    const float oLumaLin = 0.2126f * noise.o[0] + 0.3576f * noise.o[1] + 0.3576f * noise.o[2] + 0.0722f * noise.o[3];

    const ToneStats ts = buildToneStatsAndGainMap(mergedBayer, meta, wbEffective, invRange, params, mode);

    const int32_t maxBufH = kStripRows + 2 * kHaloRows;
    const int32_t maxPadH = maxBufH + 2 * kDemosaicPad;
    const bool wantGainmap = (outGainmapOrNull != nullptr && gainmapWidth > 0 && gainmapHeight > 0);
    std::vector<float> gmLog2;
    if (wantGainmap) {
        gmLog2.assign(static_cast<size_t>(gainmapWidth) * gainmapHeight, 0.f);
    }

    const bool canTryVulkan = meta.useGpuFinish && w >= 64 && params.chromaDenoisePasses > 0;
    VulkanYuvBackend* vkBackend = canTryVulkan ? &sharedVulkanBackend() : nullptr;
    if (vkBackend && !vkBackend->isAvailable()) {
        vkBackend = nullptr;
    }
    std::atomic<bool> anyVulkanUsed{false};
    std::atomic<int32_t> totalHotPixelsFixed{0};

    const float invChromaSigma2 = 1.f / (2.f * params.chromaDenoiseSigma * params.chromaDenoiseSigma);
    const float scaleGx = static_cast<float>(ts.gw - 1) / static_cast<float>(std::max(1, w - 1));
    const float scaleGy = static_cast<float>(ts.gh - 1) / static_cast<float>(std::max(1, h - 1));

    const int32_t totalStrips = (h + kStripRows - 1) / kStripRows;
    const int32_t numThreads = std::min(workerThreadCount(), std::max(1, totalStrips));

    auto processStrips = [&](int32_t threadId) {
        std::vector<float> wbStrip(static_cast<size_t>(w) * maxPadH);
        std::vector<float> greenStrip(static_cast<size_t>(w) * maxPadH);
        std::vector<float> yuvStrip(static_cast<size_t>(w) * maxBufH * 3);
        std::vector<float> yuvTmp(static_cast<size_t>(w) * maxBufH * 3);
        std::vector<float> sigmaYStrip(static_cast<size_t>(w) * maxBufH);
        std::vector<float> lumaStrip(static_cast<size_t>(w) * maxBufH);
        std::vector<float> smallBlur(static_cast<size_t>(w) * maxBufH);
        std::vector<float> largeBlur(static_cast<size_t>(w) * maxBufH);
        std::vector<float> scratch(static_cast<size_t>(w) * maxBufH);

        auto wbAt = [&](int32_t py, int32_t x) -> float {
            return wbStrip[static_cast<size_t>(py) * w + std::clamp(x, 0, w - 1)];
        };
        auto gAt = [&](int32_t py, int32_t x) -> float {
            return greenStrip[static_cast<size_t>(py) * w + std::clamp(x, 0, w - 1)];
        };

        auto gauss3H = [&](const float* src, float* dst, int32_t bufH) {
            for (int32_t ly = 0; ly < bufH; ++ly) {
                const float* sr = src + static_cast<size_t>(ly) * w;
                float* dr = dst + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    const float l = sr[std::max(0, x - 1)];
                    const float c = sr[x];
                    const float r = sr[std::min(w - 1, x + 1)];
                    dr[x] = 0.25f * l + 0.50f * c + 0.25f * r;
                }
            }
        };
        auto gauss3V = [&](const float* src, float* dst, int32_t bufH) {
            for (int32_t ly = 0; ly < bufH; ++ly) {
                const float* ru = src + static_cast<size_t>(std::max(0, ly - 1)) * w;
                const float* rc = src + static_cast<size_t>(ly) * w;
                const float* rd = src + static_cast<size_t>(std::min(bufH - 1, ly + 1)) * w;
                float* dr = dst + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    dr[x] = 0.25f * ru[x] + 0.50f * rc[x] + 0.25f * rd[x];
                }
            }
        };
        auto boxBlurH = [&](const float* src, float* dst, int32_t r, int32_t bufH) {
            const float inv = 1.f / static_cast<float>(2 * r + 1);
            for (int32_t ly = 0; ly < bufH; ++ly) {
                const float* sr = src + static_cast<size_t>(ly) * w;
                float* dr = dst + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int32_t dx = -r; dx <= r; ++dx) {
                        acc += sr[std::clamp(x + dx, 0, w - 1)];
                    }
                    dr[x] = acc * inv;
                }
            }
        };
        auto boxBlurV = [&](const float* src, float* dst, int32_t r, int32_t bufH) {
            const float inv = 1.f / static_cast<float>(2 * r + 1);
            for (int32_t ly = 0; ly < bufH; ++ly) {
                float* dr = dst + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int32_t dy = -r; dy <= r; ++dy) {
                        acc += src[static_cast<size_t>(std::clamp(ly + dy, 0, bufH - 1)) * w + x];
                    }
                    dr[x] = acc * inv;
                }
            }
        };

        int32_t localHotFixed = 0;

        for (int32_t stripIdx = threadId; stripIdx < totalStrips; stripIdx += numThreads) {
            const int32_t stripY0 = stripIdx * kStripRows;
            const int32_t stripY1 = std::min(h, stripY0 + kStripRows);
            const int32_t bufY0 = stripY0 - kHaloRows;
            const int32_t bufH = (stripY1 - stripY0) + 2 * kHaloRows;
            const int32_t padY0 = bufY0 - kDemosaicPad;
            const int32_t padH = bufH + 2 * kDemosaicPad;

            // 1a. Prepare hot-pixel-suppressed, LSC-corrected, white-balanced Bayer strip.
            //     Optional Phase E (H1): row-banding offset estimate on dark rows at ISO >= 1600.
            float rowBandBias[2] = {0.f, 0.f};
            for (int32_t py = 0; py < padH; ++py) {
                const int32_t gy = mirrorIdx(padY0 + py, h);
                const bool inCountRegion = (padY0 + py >= stripY0 && padY0 + py < stripY1);
                if (meta.enableRowBandingFix && meta.iso >= 1600) {
                    double darkSum = 0.0;
                    int64_t darkCnt = 0;
                    for (int32_t x = 0; x < w; x += 8) {
                        const float rn = normPixelLinear(mergedBayer, w, h, x, gy, meta, invRange);
                        if (rn < 0.08f) {
                            darkSum += rn;
                            ++darkCnt;
                        }
                    }
                    const float meanDark = (darkCnt >= 16) ? static_cast<float>(darkSum / darkCnt) : 0.f;
                    const int par = gy & 1;
                    rowBandBias[par] = (rowBandBias[par] == 0.f) ? meanDark : (0.9f * rowBandBias[par] + 0.1f * meanDark);
                    rowBandBias[1 - par] = (rowBandBias[1 - par] == 0.f) ? meanDark : rowBandBias[1 - par];
                }
                const float rowBandDelta = (meta.enableRowBandingFix && meta.iso >= 1600)
                    ? std::clamp(0.5f * (rowBandBias[gy & 1] - rowBandBias[1 - (gy & 1)]), -0.015f, 0.015f)
                    : 0.f;
                float* dst = wbStrip.data() + static_cast<size_t>(py) * w;
                for (int32_t x = 0; x < w; ++x) {
                    const int colorIdx = bayerColorIndex(meta.cfa, x, gy);
                    float norm = std::max(0.f, normPixelLinear(mergedBayer, w, h, x, gy, meta, invRange) - rowBandDelta);

                    // 3x3 Bayer same-color hot-pixel outlier suppression (never clips real edges/stripes).
                    if (x >= 2 && x < w - 2 && gy >= 2 && gy < h - 2) {
                        std::array<float, 8> nb = {
                            normPixelLinear(mergedBayer, w, h, x - 2, gy - 2, meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x,     gy - 2, meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x + 2, gy - 2, meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x - 2, gy,     meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x + 2, gy,     meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x - 2, gy + 2, meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x,     gy + 2, meta, invRange),
                            normPixelLinear(mergedBayer, w, h, x + 2, gy + 2, meta, invRange),
                        };
                        float minN = nb[0], maxN = nb[0];
                        for (int i = 1; i < 8; ++i) {
                            minN = std::min(minN, nb[i]);
                            maxN = std::max(maxN, nb[i]);
                        }
                        if (norm > maxN || norm < minN) {
                            std::nth_element(nb.begin(), nb.begin() + 4, nb.end());
                            const float med = nb[4];
                            const float sig = std::sqrt(std::max(noise.o[colorIdx], noise.s[colorIdx] * med + noise.o[colorIdx]));
                            if (std::abs(norm - med) > std::max(0.06f, 4.5f * sig)) {
                                norm = med;
                                if (inCountRegion) ++localHotFixed;
                            }
                        }
                    }

                    const float lsc = sampleLscGain(meta.lsc, x, gy, w, h, colorIdx);
                    // PRE-WB Highlight Guard (Mandatory on BOTH front & rear lenses):
                    // Smooth, strictly monotonic ramp using smoothstep (never lets a brighter
                    // linear pixel drop darker than a dimmer neighbor — eliminates solarized gray contours!).
                    const float baseGain = lsc * wbEffective[colorIdx];
                    const float hlStart = meta.highlightGuard ? 0.84f : 0.90f;
                    const float hlT = smoothstep(hlStart, 0.99f, norm);
                    // Target neutral gain floor guarantees monotonic output: never drops below hlStart * baseGain.
                    const float rawWb = norm * baseGain;
                    const float neutTarget = norm * std::max(1.f, lsc * 0.65f + 0.35f);
                    const float blendVal = rawWb + (neutTarget - rawWb) * (hlT * 0.85f);
                    // Enforce strict non-decreasing floor so brighter raw inputs never invert darker.
                    const float monoFloor = std::min(norm, hlStart) * baseGain;
                    dst[x] = std::max(monoFloor, blendVal);
                }
            }

            // 1b. RCD (Ratio Corrected Demosaicing) — Pass A: edge-directed green channel.
            for (int32_t py = 1; py < padH - 1; ++py) {
                const int32_t gy = mirrorIdx(padY0 + py, h);
                const int32_t pyM1 = std::max(0, py - 1);
                const int32_t pyP1 = std::min(padH - 1, py + 1);
                const int32_t pyM2 = std::max(0, py - 2);
                const int32_t pyP2 = std::min(padH - 1, py + 2);
                float* gRow = greenStrip.data() + static_cast<size_t>(py) * w;

                for (int32_t x = 0; x < w; ++x) {
                    const int colorIdx = bayerColorIndex(meta.cfa, x, gy);
                    const float c = wbAt(py, x);
                    if (colorIdx == 1 || colorIdx == 2) {
                        gRow[x] = c;
                        continue;
                    }

                    const int32_t xm1 = mirrorIdx(x - 1, w);
                    const int32_t xp1 = mirrorIdx(x + 1, w);
                    const int32_t xm2 = mirrorIdx(x - 2, w);
                    const int32_t xp2 = mirrorIdx(x + 2, w);

                    const float l1 = wbAt(py, xm1), r1 = wbAt(py, xp1);
                    const float n1 = wbAt(pyM1, x), s1 = wbAt(pyP1, x);
                    const float l2 = wbAt(py, xm2), r2 = wbAt(py, xp2);
                    const float n2 = wbAt(pyM2, x), s2 = wbAt(pyP2, x);

                    // Low-pass + second-difference directional gradients (suppresses zipper on stripes!).
                    const float gradH = std::abs(l1 - r1) + std::abs(2.f * c - l2 - r2)
                                      + 0.5f * (std::abs(wbAt(pyM1, xm1) - wbAt(pyM1, xp1))
                                              + std::abs(wbAt(pyP1, xm1) - wbAt(pyP1, xp1)));
                    const float gradV = std::abs(n1 - s1) + std::abs(2.f * c - n2 - s2)
                                      + 0.5f * (std::abs(wbAt(pyM1, xm1) - wbAt(pyP1, xm1))
                                              + std::abs(wbAt(pyM1, xp1) - wbAt(pyP1, xp1)));

                    // Ratio-corrected directional green estimates (clamped softly to prevent ringing).
                    const float gH = std::clamp(0.5f * (l1 + r1) + 0.25f * (2.f * c - l2 - r2),
                                                std::max(0.f, std::min(l1, r1) - 0.15f * std::abs(l1 - r1)),
                                                std::max(l1, r1) + 0.15f * std::abs(l1 - r1) + 1e-4f);
                    const float gV = std::clamp(0.5f * (n1 + s1) + 0.25f * (2.f * c - n2 - s2),
                                                std::max(0.f, std::min(n1, s1) - 0.15f * std::abs(n1 - s1)),
                                                std::max(n1, s1) + 0.15f * std::abs(n1 - s1) + 1e-4f);

                    // Strong squared-gradient weighting picks the true edge orientation cleanly.
                    const float wH = gradV * gradV + 1e-8f;
                    const float wV = gradH * gradH + 1e-8f;
                    gRow[x] = std::max(0.f, (wH * gH + wV * gV) / (wH + wV));
                }
            }

            // 1c. RCD Pass B (color-difference R/B interpolation) -> CCM -> AWB nudge -> Tone map -> sRGB -> Contrast.
            for (int32_t ly = 0; ly < bufH; ++ly) {
                const int32_t py = ly + kDemosaicPad;
                const int32_t gy = mirrorIdx(bufY0 + ly, h);
                float* rowYuv = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
                float* rowSig = sigmaYStrip.data() + static_cast<size_t>(ly) * w;
                const float fgy = static_cast<float>(gy) * scaleGy;

                for (int32_t x = 0; x < w; ++x) {
                    const int colorIdx = bayerColorIndex(meta.cfa, x, gy);
                    const float gCam = gAt(py, x);
                    const int32_t xm1 = mirrorIdx(x - 1, w);
                    const int32_t xp1 = mirrorIdx(x + 1, w);

                    float rCam = 0.f, bCam = 0.f;
                    if (colorIdx == 0) {
                        rCam = wbAt(py, x);
                        const float nw = wbAt(py - 1, xm1), gNW = gAt(py - 1, xm1);
                        const float ne = wbAt(py - 1, xp1), gNE = gAt(py - 1, xp1);
                        const float sw = wbAt(py + 1, xm1), gSW = gAt(py + 1, xm1);
                        const float se = wbAt(py + 1, xp1), gSE = gAt(py + 1, xp1);
                        const float dNW = std::abs(nw - se) + std::abs((nw - gNW) - (se - gSE));
                        const float dNE = std::abs(ne - sw) + std::abs((ne - gNE) - (sw - gSW));
                        const float wNW = dNE * dNE + 1e-8f;
                        const float wNE = dNW * dNW + 1e-8f;
                        const float cNW = 0.5f * ((nw - gNW) + (se - gSE));
                        const float cNE = 0.5f * ((ne - gNE) + (sw - gSW));
                        bCam = std::max(0.f, gCam + (wNW * cNW + wNE * cNE) / (wNW + wNE));
                    } else if (colorIdx == 3) {
                        bCam = wbAt(py, x);
                        const float nw = wbAt(py - 1, xm1), gNW = gAt(py - 1, xm1);
                        const float ne = wbAt(py - 1, xp1), gNE = gAt(py - 1, xp1);
                        const float sw = wbAt(py + 1, xm1), gSW = gAt(py + 1, xm1);
                        const float se = wbAt(py + 1, xp1), gSE = gAt(py + 1, xp1);
                        const float dNW = std::abs(nw - se) + std::abs((nw - gNW) - (se - gSE));
                        const float dNE = std::abs(ne - sw) + std::abs((ne - gNE) - (sw - gSW));
                        const float wNW = dNE * dNE + 1e-8f;
                        const float wNE = dNW * dNW + 1e-8f;
                        const float cNW = 0.5f * ((nw - gNW) + (se - gSE));
                        const float cNE = 0.5f * ((ne - gNE) + (sw - gSW));
                        rCam = std::max(0.f, gCam + (wNW * cNW + wNE * cNE) / (wNW + wNE));
                    } else {
                        const int horizColor = bayerColorIndex(meta.cfa, xp1, gy);
                        const float hDiff = 0.5f * ((wbAt(py, xm1) - gAt(py, xm1)) + (wbAt(py, xp1) - gAt(py, xp1)));
                        const float vDiff = 0.5f * ((wbAt(py - 1, x) - gAt(py - 1, x)) + (wbAt(py + 1, x) - gAt(py + 1, x)));
                        if (horizColor == 0) {
                            rCam = std::max(0.f, gCam + hDiff);
                            bCam = std::max(0.f, gCam + vDiff);
                        } else {
                            rCam = std::max(0.f, gCam + vDiff);
                            bCam = std::max(0.f, gCam + hDiff);
                        }
                    }

                    const float rLinRaw = (meta.ccm[0] * rCam + meta.ccm[1] * gCam + meta.ccm[2] * bCam) * ts.wbNudgeR;
                    const float gLinRaw = (meta.ccm[3] * rCam + meta.ccm[4] * gCam + meta.ccm[5] * bCam) * ts.wbNudgeG;
                    const float bLinRaw = (meta.ccm[6] * rCam + meta.ccm[7] * gCam + meta.ccm[8] * bCam) * ts.wbNudgeB;

                    float rLin = std::max(0.f, (rLinRaw - ts.blackAnchor) * ts.whiteScale);
                    float gLin = std::max(0.f, (gLinRaw - ts.blackAnchor) * ts.whiteScale);
                    float bLin = std::max(0.f, (bLinRaw - ts.blackAnchor) * ts.whiteScale);

                    // Backlit purple/violet lateral-CA fringe guard strictly adjacent to saturated highlights.
                    if (meta.highlightGuard && rLin > gLin * 1.18f && bLin > gLin * 1.12f) {
                        const float nbMax = std::max({
                            wbAt(py, xm1), wbAt(py, xp1),
                            wbAt(py - 1, x), wbAt(py + 1, x),
                            wbAt(py, x)
                        });
                        if (nbMax > 0.90f) {
                            const float pfW = smoothstep(0.90f, 1.00f, nbMax) * 0.72f;
                            const float gRef = std::max(gLin, 0.2126f * rLin + 0.7152f * gLin + 0.0722f * bLin);
                            rLin += (gRef - rLin) * pfW;
                            bLin += (gRef - bLin) * pfW;
                        }
                    }

                    const float localGain = sampleBilinear(ts.gainMap, ts.gw, ts.gh, static_cast<float>(x) * scaleGx, fgy);
                    float hdrBoost = 1.0f;
                    if (meta.hdrHighlightMap && meta.hdrMapW > 0 && meta.hdrMapH > 0) {
                        const float maxCamPre = std::max({rCam, gCam, bCam});
                        if (maxCamPre > 0.88f) {
                            const int32_t hx = std::clamp(x >> 2, 0, meta.hdrMapW - 1);
                            const int32_t hy = std::clamp(gy >> 2, 0, meta.hdrMapH - 1);
                            const float ratio = std::clamp(meta.hdrHighlightMap[static_cast<size_t>(hy) * meta.hdrMapW + hx], 1.f, 6.f);
                            const float blend = smoothstep(0.88f, 0.99f, maxCamPre);
                            hdrBoost = 1.f + (ratio - 1.f) * blend;
                        }
                    }
                    const float rHdr = rLin * localGain * hdrBoost;
                    const float gHdr = gLin * localGain * hdrBoost;
                    const float bHdr = bLin * localGain * hdrBoost;

                    const float maxCh = std::max({rHdr, gHdr, bHdr});
                    float rSdr = rHdr, gSdr = gHdr, bSdr = bHdr;
                    if (maxCh > params.highlightKnee) {
                        // AgX-style linear inset -> monotonic highlight shoulder -> outset matrix
                        // smoothly rolls bright curtains/bulbs/skies toward warm cream/white without hue skew!
                        static constexpr float kAgxInset[9] = {
                            0.84247906f, 0.07843360f, 0.07922375f,
                            0.04232824f, 0.87846864f, 0.07916613f,
                            0.04237565f, 0.07843360f, 0.87914297f
                        };
                        static constexpr float kAgxOutset[9] = {
                            1.19687900f, -0.09802088f, -0.09902974f,
                            -0.05289685f, 1.15190313f, -0.09896118f,
                            -0.05297163f, -0.09804345f, 1.15107368f
                        };
                        const float inR = std::max(0.f, kAgxInset[0] * rHdr + kAgxInset[1] * gHdr + kAgxInset[2] * bHdr);
                        const float inG = std::max(0.f, kAgxInset[3] * rHdr + kAgxInset[4] * gHdr + kAgxInset[5] * bHdr);
                        const float inB = std::max(0.f, kAgxInset[6] * rHdr + kAgxInset[7] * gHdr + kAgxInset[8] * bHdr);
                        const float agxR = applyHighlightShoulder(inR, params.highlightKnee);
                        const float agxG = applyHighlightShoulder(inG, params.highlightKnee);
                        const float agxB = applyHighlightShoulder(inB, params.highlightKnee);
                        const float outR = clamp01(kAgxOutset[0] * agxR + kAgxOutset[1] * agxG + kAgxOutset[2] * agxB);
                        const float outG = clamp01(kAgxOutset[3] * agxR + kAgxOutset[4] * agxG + kAgxOutset[5] * agxB);
                        const float outB = clamp01(kAgxOutset[6] * agxR + kAgxOutset[7] * agxG + kAgxOutset[8] * agxB);

                        const float rolled = applyHighlightShoulder(maxCh, params.highlightKnee);
                        const float sc = rolled / maxCh;
                        const float agxBlend = smoothstep(params.highlightKnee, params.highlightKnee + 0.55f, maxCh);
                        rSdr = (rHdr * sc) + (outR - (rHdr * sc)) * (agxBlend * 0.65f);
                        gSdr = (gHdr * sc) + (outG - (gHdr * sc)) * (agxBlend * 0.65f);
                        bSdr = (bHdr * sc) + (outB - (bHdr * sc)) * (agxBlend * 0.65f);

                        // Strictly continuous, smoothstep post-WB/CCM highlight neutralizer (uses demosaiced
                        // smooth luminance — NO single-site Bayer reads and NO discontinuous if/else jumps!).
                        // Prevents both jagged gray/white posterized contours AND white-cap purple/magenta clipping.
                        const float hiLuma = 0.2126f * rSdr + 0.7152f * gSdr + 0.0722f * bSdr;
                        const float maxCam = std::max({rCam, gCam, bCam});
                        // Suppress raw desat when ONLY Red is elevated on warm side-lit skin (closes the
                        // chalky-grey cheek loophole WITHOUT letting blue/white magenta clipping return!).
                        const float desatRawBase = smoothstep(0.84f, 1.02f, maxCam);
                        const float isWarmRedOnly = smoothstep(0.06f, 0.18f, rCam - gCam) *
                                                    (1.f - smoothstep(0.76f, 0.90f, bCam));
                        const float desatRaw = desatRawBase * (1.f - isWarmRedOnly);
                        const float desatHdr = smoothstep(params.highlightKnee, params.highlightKnee + 0.36f, maxCh);
                        const float lumaGate = smoothstep(0.75f, 0.96f, hiLuma);
                        const float desat = std::max(desatRaw, desatHdr * lumaGate) * 0.95f;
                        // Preserve monotonic brightness during desaturation toward neutral white.
                        const float targetW = std::max(hiLuma, (rSdr + gSdr + bSdr) * (1.f / 3.f) * 0.98f);
                        rSdr += (targetW - rSdr) * desat;
                        gSdr += (targetW - gSdr) * desat;
                        bSdr += (targetW - bSdr) * desat;
                    }

                    if (wantGainmap && ly >= kHaloRows && ly < bufH - kHaloRows) {
                        if ((gy % 4 == 0) && (x % 4 == 0)) {
                            const int32_t gmx = std::min(gainmapWidth - 1, x / 4);
                            const int32_t gmy = std::min(gainmapHeight - 1, gy / 4);
                            const float hdrY = std::max(1e-4f, 0.2126f * rHdr + 0.7152f * gHdr + 0.0722f * bHdr);
                            const float sdrY = std::max(1e-4f, 0.2126f * rSdr + 0.7152f * gSdr + 0.0722f * bSdr);
                            const float maxRatio = meta.enableTrueHdrGainmap ? 8.f : 4.f;
                            gmLog2[static_cast<size_t>(gmy) * gainmapWidth + gmx] =
                                std::log2(std::clamp(hdrY / sdrY, 1.f, maxRatio));
                        }
                    }

                    // Propagate linear Camera2 SENSOR_NOISE_PROFILE (with O=0 read-noise floor fix)
                    // and max per-channel LSC gain (covers 3.16x corners on Redmi 17!).
                    const float yLinEst = clamp01(0.2126f * rLin + 0.7152f * gLin + 0.0722f * bLin);
                    const float ySdrEst = clamp01(0.2126f * rSdr + 0.7152f * gSdr + 0.0722f * bSdr);
                    const float lscR = sampleLscGain(meta.lsc, x, gy, w, h, 0);
                    const float lscG = sampleLscGain(meta.lsc, x, gy, w, h, 1);
                    const float lscB = sampleLscGain(meta.lsc, x, gy, w, h, 3);
                    const float lscEff = 0.55f * lscG + 0.45f * std::max({lscR, lscG, lscB});
                    const float ySdrG = linearToSrgb(ySdrEst);
                    const float stdLin = std::sqrt(std::max(oLumaLin, sLumaLin * yLinEst + oLumaLin)) * mergedNoiseFactor;
                    const float sigmaSrgb = stdLin * localGain * lscEff * linearToSrgbDeriv(ySdrEst) *
                                            applyRichContrastDeriv(ySdrG, params.contrastStrength) * 1.15f;
                    rowSig[x] = std::clamp(sigmaSrgb, 0.004f, 0.16f);

                    float r = applyRichContrastCurve(linearToSrgb(rSdr), params.contrastStrength);
                    float g = applyRichContrastCurve(linearToSrgb(gSdr), params.contrastStrength);
                    float b = applyRichContrastCurve(linearToSrgb(bSdr), params.contrastStrength);

                    float yS = 0.f, uS = 0.f, vS = 0.f;
                    rgbToYuv(r, g, b, yS, uS, vS);
                    rowYuv[x * 3 + 0] = yS;
                    rowYuv[x * 3 + 1] = uS;
                    rowYuv[x * 3 + 2] = vS;
                }
            }

            // 1b. 3x3 median pre-pass on Cb/Cr (U/V) when effectiveIso > 1000:
            //     Crushes isolated 1-2px magenta/green impulse chroma spikes before bilateral filtering
            //     while preserving luma (Y) and sharp edges identically (zero blur on text/hair!).
            if (params.chromaMedianPrepass) {
                std::memcpy(yuvTmp.data(), yuvStrip.data(), static_cast<size_t>(w) * bufH * 3 * sizeof(float));
                for (int32_t ly = 1; ly < bufH - 1; ++ly) {
                    const float* rU = yuvStrip.data() + static_cast<size_t>(ly - 1) * w * 3;
                    const float* rC = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
                    const float* rD = yuvStrip.data() + static_cast<size_t>(ly + 1) * w * 3;
                    float* dst = yuvTmp.data() + static_cast<size_t>(ly) * w * 3;
                    for (int32_t x = 1; x < w - 1; ++x) {
                        float uVals[9], vVals[9];
                        int k = 0;
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            const int32_t col = (x + dx) * 3;
                            uVals[k] = rU[col + 1]; vVals[k] = rU[col + 2]; ++k;
                            uVals[k] = rC[col + 1]; vVals[k] = rC[col + 2]; ++k;
                            uVals[k] = rD[col + 1]; vVals[k] = rD[col + 2]; ++k;
                        }
                        dst[x * 3 + 1] = median9(uVals);
                        dst[x * 3 + 2] = median9(vVals);
                    }
                }
                yuvStrip.swap(yuvTmp);
            }

            // 2. Multi-scale À-Trous YUV chroma bilateral + noise-model-driven luma denoise.
            //    Runs on ARM Mali-G52 Vulkan compute when available, or identical CPU fallback otherwise.
            bool gpuDone = false;
            if (vkBackend) {
                gpuDone = vkBackend->processStrip(
                    yuvStrip.data(),
                    sigmaYStrip.data(),
                    w,
                    bufH,
                    params.chromaDenoisePasses,
                    params.chromaDenoiseSigma,
                    params.lumaDenoiseStrength,
                    params.atrousLumaScale,
                    params.shadowChromaSigma,
                    params.chromaEdgeWeight);
                if (gpuDone) {
                    anyVulkanUsed.store(true, std::memory_order_relaxed);
                }
            }

            if (!gpuDone) {
                for (int pass = 0; pass < params.chromaDenoisePasses; ++pass) {
                    const float* src = yuvStrip.data();
                    float* dst = yuvTmp.data();
                    std::memcpy(dst, src, static_cast<size_t>(w) * bufH * 3 * sizeof(float));

                    const int32_t step = pass + 1;
                    const int32_t radius = step * 2;
                    const float passLumaStrength = (pass == 0)
                        ? params.lumaDenoiseStrength
                        : (params.lumaDenoiseStrength * params.atrousLumaScale);
                    const bool doLuma = ((pass == 0 && params.lumaDenoiseStrength > 0.01f) ||
                                         (pass == 1 && passLumaStrength > 0.01f));
                    const float spatialCoeff = 0.14f / static_cast<float>(step * step);
                    float spatialLut[5][5];
                    for (int iy = -2; iy <= 2; ++iy) {
                        for (int ix = -2; ix <= 2; ++ix) {
                            const int ddx = ix * step;
                            const int ddy = iy * step;
                            spatialLut[iy + 2][ix + 2] = std::exp(-static_cast<float>(ddx * ddx + ddy * ddy) * spatialCoeff);
                        }
                    }

                    for (int32_t ly = radius; ly < bufH - radius; ++ly) {
                        const float* rowC = src + static_cast<size_t>(ly) * w * 3;
                        const float* sigRow = sigmaYStrip.data() + static_cast<size_t>(ly) * w;
                        float* outC = dst + static_cast<size_t>(ly) * w * 3;
                        for (int32_t x = 0; x < w; ++x) {
                            const float cy = rowC[x * 3 + 0];
                            const float cu = rowC[x * 3 + 1];
                            const float cv = rowC[x * 3 + 2];

                            const float lumaTaper = (step >= 2)
                                ? (1.f - 0.45f * clamp01((cy - 0.22f) / 0.23f))
                                : 1.f;
                            const float sigY = std::max(0.004f, sigRow[x] * passLumaStrength * lumaTaper);
                            const float invLuma2 = 0.5f / (sigY * sigY);

                            float wCSum = 1.f;
                            float uSum = cu;
                            float vSum = cv;
                            float wYSum = 1.f;
                            float ySum = cy;

                            for (int32_t iy = -2; iy <= 2; ++iy) {
                                const float* rowN = src + static_cast<size_t>(ly + iy * step) * w * 3;
                                for (int32_t ix = -2; ix <= 2; ++ix) {
                                    if (ix == 0 && iy == 0) continue;
                                    const int32_t nx = std::clamp(x + ix * step, 0, w - 1);
                                    const float dY = rowN[nx * 3 + 0] - cy;
                                    const float dU = rowN[nx * 3 + 1] - cu;
                                    const float dV = rowN[nx * 3 + 2] - cv;
                                    const float dY2 = dY * dY;
                                    const float dC2 = dU * dU + dV * dV;

                                    // Luma-guided chroma NR: keep sharp luma edge protection (dY2 * 2.5f) while
                                    // ramping chroma-diff penalty smoothly (3.0 at effIso<=500 -> 0.55 at effIso>=1000)
                                    // so daylight color edges stay crisp and high-ISO chroma spikes never self-lock.
                                    const float wC = fastExpNeg((dY2 * 2.5f + dC2 * params.chromaEdgeWeight) * invChromaSigma2);
                                    wCSum += wC;
                                    uSum += rowN[nx * 3 + 1] * wC;
                                    vSum += rowN[nx * 3 + 2] * wC;

                                    if (doLuma) {
                                        const float wY = spatialLut[iy + 2][ix + 2] *
                                            fastExpNeg((dY2 * 1.15f + dC2 * 0.8f) * invLuma2);
                                        wYSum += wY;
                                        ySum += rowN[nx * 3 + 0] * wY;
                                    }
                                }
                            }
                            if (doLuma) {
                                outC[x * 3 + 0] = ySum / wYSum;
                            }
                            outC[x * 3 + 1] = uSum / wCSum;
                            outC[x * 3 + 2] = vSum / wCSum;
                        }
                    }
                    yuvStrip.swap(yuvTmp);
                }
            }

            // 2b. Front-camera / Night aggressive wide-radius chroma-only (Cb/Cr) speckle cleanup.
            //     Fused directly into Vulkan compute when gpuDone == true; runs on CPU only on fallback!
            if (!gpuDone && params.shadowChromaSigma > 0.001f) {
                for (int sPass = 0; sPass < 2; ++sPass) {
                    const int32_t step = (sPass == 0) ? 2 : 3;
                    const int32_t radius = step * 2;
                    const float* src = yuvStrip.data();
                    float* dst = yuvTmp.data();
                    std::memcpy(dst, src, static_cast<size_t>(w) * bufH * 3 * sizeof(float));

                    const float baseInvC2 = 1.f / (2.f * params.shadowChromaSigma * params.shadowChromaSigma);
                    for (int32_t ly = radius; ly < bufH - radius; ++ly) {
                        const float* rowC = src + static_cast<size_t>(ly) * w * 3;
                        float* outC = dst + static_cast<size_t>(ly) * w * 3;
                        for (int32_t x = 0; x < w; ++x) {
                            const float cy = rowC[x * 3 + 0];
                            const float cu = rowC[x * 3 + 1];
                            const float cv = rowC[x * 3 + 2];

                            // Focus strongest chroma smoothing on dark shadows & lifted dark jackets/headboards
                            // (sRGB cy <= 0.56), relaxing cleanly above mid-gray so saturated bright colors stay crisp.
                            const float shadowT = clamp01((0.56f - cy) / 0.34f);
                            const float shadowBoost = 1.f + 3.2f * shadowT;
                            const float invC2 = baseInvC2 / (shadowBoost * shadowBoost);
                            const float ySigma = 0.105f + 0.085f * shadowT;
                            const float invY2 = 1.f / (2.f * ySigma * ySigma);

                            float wSum = 1.f;
                            float uSum = cu;
                            float vSum = cv;
                            for (int32_t iy = -2; iy <= 2; ++iy) {
                                const float* rowN = src + static_cast<size_t>(ly + iy * step) * w * 3;
                                for (int32_t ix = -2; ix <= 2; ++ix) {
                                    if (ix == 0 && iy == 0) continue;
                                    const int32_t nx = std::clamp(x + ix * step, 0, w - 1);
                                    const float dY = rowN[nx * 3 + 0] - cy;
                                    const float dU = rowN[nx * 3 + 1] - cu;
                                    const float dV = rowN[nx * 3 + 2] - cv;
                                    const float dC2 = dU * dU + dV * dV;
                                    // Low chroma-diff weight lets isolated green/magenta speckles average out cleanly!
                                    const float wC = fastExpNeg(dY * dY * invY2 + dC2 * 0.45f * invC2);
                                    wSum += wC;
                                    uSum += rowN[nx * 3 + 1] * wC;
                                    vSum += rowN[nx * 3 + 2] * wC;
                                }
                            }
                            outC[x * 3 + 1] = uSum / wSum;
                            outC[x * 3 + 2] = vSum / wSum;
                        }
                    }
                    yuvStrip.swap(yuvTmp);
                }
            }

            // 3. Selective vibrance, saturation, and skin-tone-aware natural glow.
            for (int32_t ly = 0; ly < bufH; ++ly) {
                float* row = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
                float* outLuma = lumaStrip.data() + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    const float yS = row[x * 3 + 0];
                    float uS = row[x * 3 + 1];
                    float vS = row[x * 3 + 2];

                    const float skinMask = estimateSkinMask(yS, uS, vS);
                    const float chromaMag = std::sqrt(uS * uS + vS * vS);
                    const float vibBoost = 1.f + params.vibrance * clamp01(1.f - chromaMag * 3.2f) * (1.f - 0.65f * skinMask);
                    const float darkChromaRoll = (mode == CaptureMode::NIGHT)
                        ? (1.f - 0.99f * clamp01((0.40f - yS) / 0.16f)) // Pure neutral dark sky; keeps lit signs/lamps colorful above yS=0.40
                        : (meta.isFront
                            ? (1.f - 0.62f * clamp01((0.20f - yS) / 0.15f))
                            : (1.f - 0.28f * clamp01((0.10f - yS) / 0.08f)));
                    const float satMul = (1.f + (params.saturation - 1.f) * (1.f - 0.45f * skinMask)) * vibBoost * darkChromaRoll;
                    uS *= satMul;
                    vS *= satMul;

                    // Skin-hue saturation ceiling (both lenses: ~15°-40° HSV trimmed 5%-8%)
                    // + outdoor yellow-green foliage cap (75°-140° HSV) + blue-sky cyan-drift guard.
                    float rTmp = 0.f, gTmp = 0.f, bTmp = 0.f;
                    yuvToRgb(yS, uS, vS, rTmp, gTmp, bTmp);
                    if (params.orangeSkinDesat > 0.001f) {
                        const float bandW = orangeSkinBandWeight(rTmp, gTmp, bTmp);
                        if (bandW > 0.01f) {
                            const float trim = 1.f - params.orangeSkinDesat * bandW;
                            uS *= trim;
                            vS *= trim;
                        }
                    }
                    const float folTrim = foliageSaturationTrim(rTmp, gTmp, bTmp);
                    if (folTrim < 0.999f) {
                        uS *= folTrim;
                        vS *= folTrim;
                    }
                    if (yS >= 0.55f) {
                        float rSky = 0.f, gSky = 0.f, bSky = 0.f;
                        yuvToRgb(yS, uS, vS, rSky, gSky, bSky);
                        const float gBefore = gSky;
                        clampSkyCyanDrift(rSky, gSky, bSky, yS);
                        if (gSky != gBefore) {
                            float yN = 0.f;
                            rgbToYuv(rSky, gSky, bSky, yN, uS, vS);
                        }
                    }

                    if (params.warmSkinBoost > 0.f && skinMask > 0.01f) {
                        vS += params.warmSkinBoost * skinMask * 0.42f;
                        uS -= params.warmSkinBoost * skinMask * 0.22f;
                    }

                    row[x * 3 + 1] = uS;
                    row[x * 3 + 2] = vS;
                    outLuma[x] = yS;
                }
            }

            // 4. 2-band perceptual luminance enhancement (clarity + 3x3 Gaussian fine sharpen with noise coring).
            gauss3H(lumaStrip.data(), scratch.data(), bufH);
            gauss3V(scratch.data(), smallBlur.data(), bufH);
            boxBlurH(lumaStrip.data(), scratch.data(), 4, bufH);
            boxBlurV(scratch.data(), largeBlur.data(), 4, bufH);

            // 5. Write interior rows with skin-aware sharpening protection + optional 17^3 3D LUT hook.
            for (int32_t y = stripY0; y < stripY1; ++y) {
                const int32_t ly = (y - stripY0) + kHaloRows;
                const float* row = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
                const float* origY = lumaStrip.data() + static_cast<size_t>(ly) * w;
                const float* blurS = smallBlur.data() + static_cast<size_t>(ly) * w;
                const float* blurL = largeBlur.data() + static_cast<size_t>(ly) * w;
                const float* sigRow = sigmaYStrip.data() + static_cast<size_t>(ly) * w;
                uint8_t* out = outRgbInterleaved + static_cast<size_t>(y) * w * 3;

                for (int32_t x = 0; x < w; ++x) {
                    const float y0 = origY[x];
                    const float uS = row[x * 3 + 1];
                    const float vS = row[x * 3 + 2];
                    const float skinMask = estimateSkinMask(y0, uS, vS);

                    const float fine = std::clamp(y0 - blurS[x], -params.sharpenHaloClamp, params.sharpenHaloClamp);
                    const float mid = std::clamp(y0 - blurL[x], -0.14f, 0.14f);
                    const float shadowGate = clamp01((y0 - 0.03f) / 0.12f);
                    // Noise coring prevents re-sharpening high-ISO flat wall/sky grain while keeping real edges crisp.
                    const float coreGate = (meta.iso >= 400)
                        ? smoothstep(sigRow[x] * 0.55f, sigRow[x] * 1.65f, std::abs(fine))
                        : 1.f;

                    const float edgeBypass = clamp01((std::abs(fine) - 0.035f) / 0.045f);
                    const float skinSoft = 1.f - skinMask * (1.f - edgeBypass) * (1.f - params.skinSharpenFactor);
                    const float claritySoft = 1.f - skinMask * 0.55f;

                    // On front camera, gate subtle micro-contrast by local gradient magnitude so
                    // eyes, eyebrows, hair, and clothing stay crisp while low-variance cheeks/forehead
                    // never look gritty.
                    float edgeMask = 1.f;
                    float frontEdgeCrisp = 1.f;
                    if (meta.isFront) {
                        const float localGrad = std::max(std::abs(fine), std::abs(mid) * 0.65f);
                        edgeMask = 0.20f + 0.80f * clamp01((localGrad - 0.010f) / 0.035f);
                        // Subtle +5% crispness strictly on strong hair/eyelash/fabric edges (never touches flat skin!).
                        frontEdgeCrisp = 1.f + 0.05f * smoothstep(0.55f, 0.90f, edgeMask);
                    }

                    const float yEnh = clamp01(
                        y0 + mid * params.clarityStrength * claritySoft * (meta.isFront ? edgeMask : 1.f) +
                        fine * params.sharpenStrength * frontEdgeCrisp * skinSoft * edgeMask * coreGate * (0.45f + 0.55f * shadowGate));

                    float r = 0.f, g = 0.f, b = 0.f;
                    yuvToRgb(yEnh, uS, vS, r, g, b);
                    r = clamp01(r);
                    g = clamp01(g);
                    b = clamp01(b);

                    if (lutOrNull && lutOrNull->enabled) {
                        lutOrNull->apply(r, g, b);
                    }

                    out[x * 3 + 0] = static_cast<uint8_t>(std::lround(r * 255.f));
                    out[x * 3 + 1] = static_cast<uint8_t>(std::lround(g * 255.f));
                    out[x * 3 + 2] = static_cast<uint8_t>(std::lround(b * 255.f));
                }
            }
        }

        if (localHotFixed > 0) {
            totalHotPixelsFixed.fetch_add(localHotFixed, std::memory_order_relaxed);
        }
    };

    if (numThreads <= 1) {
        processStrips(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(numThreads - 1);
        for (int32_t t = 0; t < numThreads - 1; ++t) {
            workers.emplace_back([&, t]() { processStrips(t); });
        }
        processStrips(numThreads - 1);
        for (auto& worker : workers) {
            worker.join();
        }
    }

    if (vkBackend) {
        vkBackend->releaseTransientBuffers();
    }

    stats.hotPixelsFixed = totalHotPixelsFixed.load(std::memory_order_relaxed);
    stats.usedVulkanGpu = anyVulkanUsed.load(std::memory_order_relaxed);

    if (wantGainmap) {
        float minLog = 0.f;
        float maxLog = 0.01f;
        for (float v : gmLog2) {
            minLog = std::min(minLog, v);
            maxLog = std::max(maxLog, v);
        }
        const float span = std::max(0.01f, maxLog - minLog);
        for (size_t i = 0; i < gmLog2.size(); ++i) {
            outGainmapOrNull[i] = static_cast<uint8_t>(std::lround(clamp01((gmLog2[i] - minLog) / span) * 255.f));
        }
        stats.gainmapMinLog2 = minLog;
        stats.gainmapMaxLog2 = maxLog;
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats.finishMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.peakRssKb = std::max(stats.peakRssKb, getCurrentPeakRssKb());
    return true;
}

} // namespace r17isp

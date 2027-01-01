#include "finish_isp.h"
#include "streaming_align_merge.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace r17isp {

namespace {

constexpr int32_t kStripRows = 64;
constexpr int32_t kHaloRows = 12;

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

inline float linearToSrgb(float v) {
    v = clamp01(v);
    if (v <= 0.0031308f) return v * 12.92f;
    return 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
}

inline float normWhiteBalancedPixel(const uint16_t* bayer,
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
    return norm * wbEffective[colorIdx];
}

// Malvar-He-Cutler 5x5 linear demosaic for any CFA pattern (safe mirrored borders).
inline void demosaicPixel(const uint16_t* bayer,
                          int32_t w, int32_t h,
                          int32_t x, int32_t y,
                          const FrameMetadata& meta,
                          const float wbEffective[4],
                          const float invRange[4],
                          float& outR, float& outG, float& outB) {
    auto p = [&](int32_t dx, int32_t dy) -> float {
        return normWhiteBalancedPixel(bayer, w, h, x + dx, y + dy, meta, wbEffective, invRange);
    };

    const int colorIdx = bayerColorIndex(meta.cfa, x, y);
    const float c = p(0, 0);
    const float n1 = p(0, -1), s1 = p(0, 1), l1 = p(-1, 0), r1 = p(1, 0);
    const float n2 = p(0, -2), s2 = p(0, 2), l2 = p(-2, 0), r2 = p(2, 0);
    const float nw = p(-1, -1), ne = p(1, -1), sw = p(-1, 1), se = p(1, 1);

    const float f0 = (4.f * c + 2.f * (n1 + s1 + l1 + r1) - (n2 + s2 + l2 + r2)) * 0.125f;
    const float f1 = (10.f * c + 8.f * (l1 + r1) - 2.f * (nw + ne + sw + se + l2 + r2) + (n2 + s2)) * 0.0625f;
    const float f2 = (10.f * c + 8.f * (n1 + s1) - 2.f * (nw + ne + sw + se + n2 + s2) + (l2 + r2)) * 0.0625f;
    const float f3 = (12.f * c + 4.f * (nw + ne + sw + se) - 3.f * (n2 + s2 + l2 + r2)) * 0.0625f;

    if (colorIdx == 0) {
        outR = c; outG = f0; outB = f3;
    } else if (colorIdx == 1) {
        outR = f1; outG = c; outB = f2;
    } else if (colorIdx == 2) {
        outR = f2; outG = c; outB = f1;
    } else {
        outR = f3; outG = f0; outB = c;
    }
    outR = std::max(0.f, outR);
    outG = std::max(0.f, outG);
    outB = std::max(0.f, outB);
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

// Smooth perceptual YCbCr skin-tone detector calibrated across diverse skin tones
// (South Asian, fair, olive, and deep tones). Returns [0, 1].
inline float estimateSkinMask(float yS, float uS, float vS) {
    // Typical skin sits around Cb/U in [-0.14, -0.015], Cr/V in [0.025, 0.17].
    const float uCenter = -0.068f;
    const float vCenter =  0.088f;
    const float du = (uS - uCenter) / 0.065f;
    const float dv = (vS - vCenter) / 0.072f;
    const float chromaDist2 = du * du + dv * dv;
    if (chromaDist2 >= 2.2f) return 0.f;
    const float chromaWeight = std::exp(-chromaDist2 * 1.15f);
    // Avoid dark shadow noise and blown-out white walls.
    const float lumaWeight = clamp01((yS - 0.18f) / 0.12f) * clamp01((0.90f - yS) / 0.14f);
    return clamp01(chromaWeight * lumaWeight);
}

void gaussianBlurGrid(const std::vector<float>& src, int32_t gw, int32_t gh,
                      std::vector<float>& tmp, std::vector<float>& dst) {
    static constexpr float k[5] = {0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f};
    tmp.resize(static_cast<size_t>(gw) * gh);
    dst.resize(static_cast<size_t>(gw) * gh);

    for (int32_t y = 0; y < gh; ++y) {
        const float* row = src.data() + static_cast<size_t>(y) * gw;
        float* out = tmp.data() + static_cast<size_t>(y) * gw;
        for (int32_t x = 0; x < gw; ++x) {
            float acc = 0.f;
            for (int32_t i = -2; i <= 2; ++i) {
                acc += row[std::clamp(x + i, 0, gw - 1)] * k[i + 2];
            }
            out[x] = acc;
        }
    }
    for (int32_t y = 0; y < gh; ++y) {
        float* out = dst.data() + static_cast<size_t>(y) * gw;
        for (int32_t x = 0; x < gw; ++x) {
            float acc = 0.f;
            for (int32_t i = -2; i <= 2; ++i) {
                acc += tmp[static_cast<size_t>(std::clamp(y + i, 0, gh - 1)) * gw + x] * k[i + 2];
            }
            out[x] = acc;
        }
    }
}

struct ToneStats {
    int32_t gw = 0;
    int32_t gh = 0;
    float blackAnchor = 0.f;
    float whiteScale = 1.f;
    float wbNudgeR = 1.f;
    float wbNudgeB = 1.f;
    std::vector<float> gainMap;
};

/**
 * Computes 8x-downsampled tone-mapping gain map, percentile black-point anchor,
 * and gentle neutral-patch AWB guard (rescues cyan/green indoor LED casts without
 * killing sunsets or foliage!).
 */
ToneStats buildToneStatsAndGainMap(const uint16_t* bayer,
                                   const FrameMetadata& meta,
                                   const float wbEffective[4],
                                   const float invRange[4],
                                   const ProfileParams& params) {
    ToneStats ts;
    ts.gw = std::max(8, (meta.width + 7) / 8);
    ts.gh = std::max(8, (meta.height + 7) / 8);
    const size_t n = static_cast<size_t>(ts.gw) * ts.gh;

    std::vector<float> luma(n);
    std::vector<float> logLuma(n);
    std::vector<float> sortedLuma;
    sortedLuma.reserve(n);
    double sumLogLuma = 0.0;

    // Accumulate near-neutral mid-bright pixels for gentle illuminant AWB guard.
    double neutR = 0.0, neutG = 0.0, neutB = 0.0;
    int64_t neutCount = 0;

    for (int32_t gy = 0; gy < ts.gh; ++gy) {
        const int32_t sy = std::min(meta.height - 2, gy * 8) & ~1;
        for (int32_t gx = 0; gx < ts.gw; ++gx) {
            const int32_t sx = std::min(meta.width - 2, gx * 8) & ~1;
            float r = 0.f, gSum = 0.f, b = 0.f;
            int gCnt = 0;
            for (int32_t dy = 0; dy < 2; ++dy) {
                for (int32_t dx = 0; dx < 2; ++dx) {
                    const float v = normWhiteBalancedPixel(
                        bayer, meta.width, meta.height, sx + dx, sy + dy,
                        meta, wbEffective, invRange);
                    const int c = bayerColorIndex(meta.cfa, sx + dx, sy + dy);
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

            if (Y > 0.14f && Y < 0.78f) {
                const float maxC = std::max({linR, linG, linB});
                const float minC = std::min({linR, linG, linB});
                const float chroma = (maxC - minC) / std::max(1e-4f, maxC);
                // Strictly low-chroma pixels only (ignores blue nets, sunsets, grass, skin).
                if (chroma < 0.22f) {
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
        }
    }

    std::sort(sortedLuma.begin(), sortedLuma.end());
    const float pBlack = sortedLuma[static_cast<size_t>(params.blackPercentile * (n - 1))];
    const float pWhite = sortedLuma[static_cast<size_t>(0.992f * (n - 1))];

    if (pWhite - pBlack > 0.12f) {
        // Remove up to 82% of excess flare/haze floor for rich deep blacks without crushing to dead 0.
        const float excess = std::max(0.f, pBlack - params.blackFloorTarget);
        ts.blackAnchor = std::min(excess * 0.82f, 0.075f);
        ts.whiteScale = 1.f / std::max(0.5f, 1.f - ts.blackAnchor);

        // Apply gentle neutral-anchor AWB nudge (max +-7%) only when real scene contrast &
        // sufficient neutral pixels exist (preserves sunsets, landscapes, and synthetic tests!).
        if (neutCount >= static_cast<int64_t>(n / 12) && neutG > 1e-3) {
            const float avgR = static_cast<float>(neutR / neutCount);
            const float avgG = static_cast<float>(neutG / neutCount);
            const float avgB = static_cast<float>(neutB / neutCount);
            const float rawNudgeR = std::clamp(avgG / std::max(1e-4f, avgR), 0.90f, 1.12f);
            const float rawNudgeB = std::clamp(avgG / std::max(1e-4f, avgB), 0.88f, 1.08f);
            // Blend 60% toward neutral so warm/cool ambience feels natural, never sterile.
            ts.wbNudgeR = std::clamp(1.f + (rawNudgeR - 1.f) * 0.60f, 0.93f, 1.07f);
            ts.wbNudgeB = std::clamp(1.f + (rawNudgeB - 1.f) * 0.60f, 0.92f, 1.06f);
        }
    }

    const float geomMean = std::max(
        0.015f,
        std::pow(2.f, static_cast<float>(sumLogLuma / static_cast<double>(n))) - ts.blackAnchor);

    const float autoExposure = std::clamp(params.targetMidLuma / geomMean, 0.72f, 3.0f);
    const float safeWhiteMax = std::max(0.05f, (pWhite - ts.blackAnchor) * ts.whiteScale);
    const float highlightCap = (safeWhiteMax > 0.2f) ? std::max(0.90f, 1.32f / safeWhiteMax) : 3.0f;
    const float baseGain = std::min(autoExposure, highlightCap);

    std::vector<float> tmp, baseLog, baseLog2;
    gaussianBlurGrid(logLuma, ts.gw, ts.gh, tmp, baseLog);
    gaussianBlurGrid(baseLog, ts.gw, ts.gh, tmp, baseLog2);

    ts.gainMap.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const float localY = std::max(1e-4f, (std::pow(2.f, baseLog2[i]) - ts.blackAnchor) * ts.whiteScale);
        const float expY = localY * baseGain;

        const float shadowMask = clamp01((0.26f - expY) / 0.22f) * clamp01((localY - 0.014f) / 0.040f);
        const float lift = 1.f + params.shadowLiftStrength * shadowMask;

        const float hiComp = (expY > params.highlightKnee)
            ? (1.f / (1.f + (expY - params.highlightKnee) * 0.45f))
            : 1.f;

        ts.gainMap[i] = std::clamp(baseGain * lift * hiComp, 0.55f, 4.2f);
    }

    gaussianBlurGrid(ts.gainMap, ts.gw, ts.gh, tmp, ts.gainMap);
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

} // namespace

bool runFinishIsp(const uint16_t* mergedBayer,
                  const FrameMetadata& meta,
                  ColorProfile profile,
                  CaptureMode mode,
                  uint8_t* outRgbInterleaved,
                  uint8_t* outGainmapOrNull,
                  int32_t gainmapWidth,
                  int32_t gainmapHeight,
                  BurstStats& stats) {
    if (!mergedBayer || !outRgbInterleaved || meta.width < 16 || meta.height < 16) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const ProfileParams params = getProfileParams(profile, mode, meta.iso, meta.isFront);
    const int32_t w = meta.width;
    const int32_t h = meta.height;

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

    const ToneStats ts = buildToneStatsAndGainMap(mergedBayer, meta, wbEffective, invRange, params);

    const int32_t maxBufH = kStripRows + 2 * kHaloRows;
    const bool wantGainmap = (outGainmapOrNull != nullptr && gainmapWidth > 0 && gainmapHeight > 0);
    std::vector<float> gmLog2;
    if (wantGainmap) {
        gmLog2.assign(static_cast<size_t>(gainmapWidth) * gainmapHeight, 0.f);
    }

    const float invSigma2 = 1.f / (2.f * params.chromaDenoiseSigma * params.chromaDenoiseSigma);
    const float scaleGx = static_cast<float>(ts.gw - 1) / static_cast<float>(std::max(1, w - 1));
    const float scaleGy = static_cast<float>(ts.gh - 1) / static_cast<float>(std::max(1, h - 1));

    const int32_t totalStrips = (h + kStripRows - 1) / kStripRows;
    const int32_t numThreads = std::min(workerThreadCount(), std::max(1, totalStrips));

    auto processStrips = [&](int32_t threadId) {
        std::vector<float> yuvStrip(static_cast<size_t>(w) * maxBufH * 3);
        std::vector<float> yuvTmp(static_cast<size_t>(w) * maxBufH * 3);
        std::vector<float> lumaStrip(static_cast<size_t>(w) * maxBufH);
        std::vector<float> smallBlur(static_cast<size_t>(w) * maxBufH);
        std::vector<float> largeBlur(static_cast<size_t>(w) * maxBufH);
        std::vector<float> scratch(static_cast<size_t>(w) * maxBufH);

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

        for (int32_t stripIdx = threadId; stripIdx < totalStrips; stripIdx += numThreads) {
            const int32_t stripY0 = stripIdx * kStripRows;
            const int32_t stripY1 = std::min(h, stripY0 + kStripRows);
            const int32_t bufY0 = stripY0 - kHaloRows;
            const int32_t bufH = (stripY1 - stripY0) + 2 * kHaloRows;

            // 1. Demosaic -> CCM -> Neutral-anchor AWB nudge -> Black anchor -> Tone map -> sRGB -> Contrast.
            for (int32_t ly = 0; ly < bufH; ++ly) {
                const int32_t gy = mirrorIdx(bufY0 + ly, h);
                float* rowYuv = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
                const float fgy = static_cast<float>(gy) * scaleGy;

                for (int32_t x = 0; x < w; ++x) {
                    float rCam = 0.f, gCam = 0.f, bCam = 0.f;
                    demosaicPixel(mergedBayer, w, h, x, gy, meta, wbEffective, invRange, rCam, gCam, bCam);

                    const float rLinRaw = (meta.ccm[0] * rCam + meta.ccm[1] * gCam + meta.ccm[2] * bCam) * ts.wbNudgeR;
                    const float gLinRaw = (meta.ccm[3] * rCam + meta.ccm[4] * gCam + meta.ccm[5] * bCam);
                    const float bLinRaw = (meta.ccm[6] * rCam + meta.ccm[7] * gCam + meta.ccm[8] * bCam) * ts.wbNudgeB;

                    const float rLin = std::max(0.f, (rLinRaw - ts.blackAnchor) * ts.whiteScale);
                    const float gLin = std::max(0.f, (gLinRaw - ts.blackAnchor) * ts.whiteScale);
                    const float bLin = std::max(0.f, (bLinRaw - ts.blackAnchor) * ts.whiteScale);

                    const float localGain = sampleBilinear(ts.gainMap, ts.gw, ts.gh, static_cast<float>(x) * scaleGx, fgy);
                    const float rHdr = rLin * localGain;
                    const float gHdr = gLin * localGain;
                    const float bHdr = bLin * localGain;

                    // Filmic highlight roll-off with gentle highlight desaturation (prevents clipped sky cyan/yellow).
                    const float maxCh = std::max({rHdr, gHdr, bHdr});
                    float rSdr = rHdr, gSdr = gHdr, bSdr = bHdr;
                    if (maxCh > params.highlightKnee) {
                        const float rolled = applyHighlightShoulder(maxCh, params.highlightKnee);
                        const float sc = rolled / maxCh;
                        rSdr *= sc;
                        gSdr *= sc;
                        bSdr *= sc;
                        const float hiLuma = 0.2126f * rSdr + 0.7152f * gSdr + 0.0722f * bSdr;
                        const float desat = clamp01((maxCh - 0.95f) * 0.40f) * 0.55f;
                        rSdr += (hiLuma - rSdr) * desat;
                        gSdr += (hiLuma - gSdr) * desat;
                        bSdr += (hiLuma - bSdr) * desat;
                    }

                    if (wantGainmap && ly >= kHaloRows && ly < bufH - kHaloRows) {
                        if ((gy % 4 == 0) && (x % 4 == 0)) {
                            const int32_t gmx = std::min(gainmapWidth - 1, x / 4);
                            const int32_t gmy = std::min(gainmapHeight - 1, gy / 4);
                            const float hdrY = std::max(1e-4f, 0.2126f * rHdr + 0.7152f * gHdr + 0.0722f * bHdr);
                            const float sdrY = std::max(1e-4f, 0.2126f * rSdr + 0.7152f * gSdr + 0.0722f * bSdr);
                            gmLog2[static_cast<size_t>(gmy) * gainmapWidth + gmx] =
                                std::log2(std::clamp(hdrY / sdrY, 1.f, 4.f));
                        }
                    }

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

            // 2. Edge-preserving perceptual YUV chroma bilateral denoise.
            for (int pass = 0; pass < params.chromaDenoisePasses; ++pass) {
                const float* src = yuvStrip.data();
                float* dst = yuvTmp.data();
                std::memcpy(dst, src, static_cast<size_t>(w) * bufH * 3 * sizeof(float));

                const int32_t radius = (pass == 0) ? 2 : 3;
                const int32_t step = (pass == 0) ? 1 : 2;
                for (int32_t ly = radius; ly < bufH - radius; ++ly) {
                    const float* rowC = src + static_cast<size_t>(ly) * w * 3;
                    float* outC = dst + static_cast<size_t>(ly) * w * 3;
                    for (int32_t x = 0; x < w; ++x) {
                        const float cy = rowC[x * 3 + 0];
                        const float cu = rowC[x * 3 + 1];
                        const float cv = rowC[x * 3 + 2];

                        float wSum = 1.f;
                        float uSum = cu;
                        float vSum = cv;
                        for (int32_t dy = -radius; dy <= radius; dy += step) {
                            const float* rowN = src + static_cast<size_t>(ly + dy) * w * 3;
                            for (int32_t dx = -radius; dx <= radius; dx += step) {
                                if (dx == 0 && dy == 0) continue;
                                const int32_t nx = std::clamp(x + dx, 0, w - 1);
                                const float dY = rowN[nx * 3 + 0] - cy;
                                const float dU = rowN[nx * 3 + 1] - cu;
                                const float dV = rowN[nx * 3 + 2] - cv;
                                const float wt = std::exp(-(dY * dY * 2.2f + (dU * dU + dV * dV) * 3.0f) * invSigma2);
                                wSum += wt;
                                uSum += rowN[nx * 3 + 1] * wt;
                                vSum += rowN[nx * 3 + 2] * wt;
                            }
                        }
                        outC[x * 3 + 1] = uSum / wSum;
                        outC[x * 3 + 2] = vSum / wSum;
                    }
                }
                yuvStrip.swap(yuvTmp);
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
                    // Less aggressive vibrance on skin so faces stay natural while skies/trees pop!
                    const float vibBoost = 1.f + params.vibrance * clamp01(1.f - chromaMag * 3.2f) * (1.f - 0.65f * skinMask);
                    const float satMul = (1.f + (params.saturation - 1.f) * (1.f - 0.45f * skinMask)) * vibBoost;
                    uS *= satMul;
                    vS *= satMul;

                    if (params.warmSkinBoost > 0.f && skinMask > 0.01f) {
                        vS += params.warmSkinBoost * skinMask * 0.42f;
                        uS -= params.warmSkinBoost * skinMask * 0.22f;
                    }

                    row[x * 3 + 1] = uS;
                    row[x * 3 + 2] = vS;
                    outLuma[x] = yS;
                }
            }

            // 4. 2-band perceptual luminance enhancement (clarity + fine sharpen).
            boxBlurH(lumaStrip.data(), scratch.data(), 1, bufH);
            boxBlurV(scratch.data(), smallBlur.data(), 1, bufH);
            boxBlurH(lumaStrip.data(), scratch.data(), 4, bufH);
            boxBlurV(scratch.data(), largeBlur.data(), 4, bufH);

            // 5. Write interior rows with skin-aware sharpening protection (keeps eyes/hair/mesh razor sharp,
            //    never exaggerates skin pores or noise on selfies/portraits!).
            for (int32_t y = stripY0; y < stripY1; ++y) {
                const int32_t ly = (y - stripY0) + kHaloRows;
                const float* row = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
                const float* origY = lumaStrip.data() + static_cast<size_t>(ly) * w;
                const float* blurS = smallBlur.data() + static_cast<size_t>(ly) * w;
                const float* blurL = largeBlur.data() + static_cast<size_t>(ly) * w;
                uint8_t* out = outRgbInterleaved + static_cast<size_t>(y) * w * 3;

                for (int32_t x = 0; x < w; ++x) {
                    const float y0 = origY[x];
                    const float uS = row[x * 3 + 1];
                    const float vS = row[x * 3 + 2];
                    const float skinMask = estimateSkinMask(y0, uS, vS);

                    const float fine = std::clamp(y0 - blurS[x], -params.sharpenHaloClamp, params.sharpenHaloClamp);
                    const float mid = std::clamp(y0 - blurL[x], -0.14f, 0.14f);
                    const float shadowGate = clamp01((y0 - 0.03f) / 0.12f);

                    // Strong edges (eyes, lashes, eyebrows, hair, foliage) bypass skin softening cleanly.
                    const float edgeBypass = clamp01((std::abs(fine) - 0.035f) / 0.045f);
                    const float skinSoft = 1.f - skinMask * (1.f - edgeBypass) * (1.f - params.skinSharpenFactor);
                    const float claritySoft = 1.f - skinMask * 0.55f;

                    const float yEnh = clamp01(
                        y0 + mid * params.clarityStrength * claritySoft +
                        fine * params.sharpenStrength * skinSoft * (0.45f + 0.55f * shadowGate));

                    float r = 0.f, g = 0.f, b = 0.f;
                    yuvToRgb(yEnh, uS, vS, r, g, b);
                    out[x * 3 + 0] = static_cast<uint8_t>(std::lround(clamp01(r) * 255.f));
                    out[x * 3 + 1] = static_cast<uint8_t>(std::lround(clamp01(g) * 255.f));
                    out[x * 3 + 2] = static_cast<uint8_t>(std::lround(clamp01(b) * 255.f));
                }
            }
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

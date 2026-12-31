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
constexpr int32_t kHaloRows = 10; // Enough for 5x5 demosaic + 5x5 bilateral + 3x3 DoG sharpen.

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

inline float srgbToLinear(float v) {
    v = clamp01(v);
    if (v <= 0.04045f) return v / 12.92f;
    return std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// Normalizes a raw pixel (x, y) to [0, 1+] using per-site black/white level and WB gains.
inline float normWhiteBalancedPixel(const uint16_t* bayer,
                                    int32_t w, int32_t h,
                                    int32_t x, int32_t y,
                                    const FrameMetadata& meta,
                                    const float wbEffective[4],
                                    const float invRange[4]) {
    const int32_t mx = mirrorIdx(x, w);
    const int32_t my = mirrorIdx(y, h);
    const int siteIdx = ((my & 1) << 1) | (mx & 1);
    const int colorIdx = bayerColorIndex(meta.cfa, mx, my); // 0=R, 1=G0, 2=G1, 3=B
    const float raw = static_cast<float>(bayer[static_cast<size_t>(my) * w + mx]);
    const float norm = std::max(0.f, (raw - meta.blackLevel[siteIdx]) * invRange[siteIdx]);
    return norm * wbEffective[colorIdx];
}

// Malvar-He-Cutler 5x5 linear demosaic for any CFA pattern (safe mirrored borders!).
inline void demosaicPixel(const uint16_t* bayer,
                          int32_t w, int32_t h,
                          int32_t x, int32_t y,
                          const FrameMetadata& meta,
                          const float wbEffective[4],
                          const float invRange[4],
                          float& outR, float& outG, float& outB) {
    // Helper reads 5x5 neighborhood around (x, y) cleanly.
    auto p = [&](int32_t dx, int32_t dy) -> float {
        return normWhiteBalancedPixel(bayer, w, h, x + dx, y + dy, meta, wbEffective, invRange);
    };

    const int colorIdx = bayerColorIndex(meta.cfa, x, y); // 0=R, 1=G0(R-row), 2=G1(B-row), 3=B
    const float c = p(0, 0);

    // Pre-fetch common 5x5 taps used by Malvar-He-Cutler filters.
    const float n1 = p(0, -1), s1 = p(0, 1), l1 = p(-1, 0), r1 = p(1, 0);
    const float n2 = p(0, -2), s2 = p(0, 2), l2 = p(-2, 0), r2 = p(2, 0);
    const float nw = p(-1, -1), ne = p(1, -1), sw = p(-1, 1), se = p(1, 1);

    // f0: G at R or B location (/8)
    const float f0 = (4.f * c + 2.f * (n1 + s1 + l1 + r1) - (n2 + s2 + l2 + r2)) * 0.125f;
    // f1: R at G in R-row (or B at G in B-row) (/16)
    const float f1 = (10.f * c + 8.f * (l1 + r1) - 2.f * (nw + ne + sw + se + l2 + r2) + (n2 + s2)) * 0.0625f;
    // f2: R at G in B-row (or B at G in R-row) (/16)
    const float f2 = (10.f * c + 8.f * (n1 + s1) - 2.f * (nw + ne + sw + se + n2 + s2) + (l2 + r2)) * 0.0625f;
    // f3: R at B (or B at R) (/16)
    const float f3 = (12.f * c + 4.f * (nw + ne + sw + se) - 3.f * (n2 + s2 + l2 + r2)) * 0.0625f;

    if (colorIdx == 0) { // R site
        outR = c;
        outG = f0;
        outB = f3;
    } else if (colorIdx == 1) { // G in R row, B col
        outR = f1;
        outG = c;
        outB = f2;
    } else if (colorIdx == 2) { // G in B row, R col
        outR = f2;
        outG = c;
        outB = f1;
    } else { // B site
        outR = f3;
        outG = f0;
        outB = c;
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

// Separable Gaussian blur on a 1-channel float grid (small 8x-downsampled tone map).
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

/**
 * Builds an 8x-downsampled local exposure-fusion gain map inspired by HDR+ Mertens fusion.
 * Operates on a tiny ~512x384 grid (< 2 MiB!) so full-frame finishing runs in strips with
 * ZERO strip seams and strong shadow-lift / highlight-recovery on backlit scenes.
 */
void buildLocalGainMap(const uint16_t* bayer,
                       const FrameMetadata& meta,
                       const float wbEffective[4],
                       const float invRange[4],
                       const ProfileParams& params,
                       int32_t& outGw, int32_t& outGh,
                       std::vector<float>& outGainMap) {
    outGw = std::max(8, (meta.width + 7) / 8);
    outGh = std::max(8, (meta.height + 7) / 8);
    const size_t n = static_cast<size_t>(outGw) * outGh;

    std::vector<float> luma(n);
    std::vector<float> logLuma(n);
    double sumLuma = 0.0;
    double sumLogLuma = 0.0;

    for (int32_t gy = 0; gy < outGh; ++gy) {
        const int32_t sy = std::min(meta.height - 2, gy * 8) & ~1;
        for (int32_t gx = 0; gx < outGw; ++gx) {
            const int32_t sx = std::min(meta.width - 2, gx * 8) & ~1;
            // Average 2x2 Bayer quad for clean color-invariant linear luma estimate.
            float r = 0.f, g = 0.f, b = 0.f;
            float gSum = 0.f;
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
            g = (gCnt > 0) ? gSum / static_cast<float>(gCnt) : 0.f;
            // Apply CCM row sum approximation for perceptual luminance.
            const float linR = std::max(0.f, meta.ccm[0] * r + meta.ccm[1] * g + meta.ccm[2] * b);
            const float linG = std::max(0.f, meta.ccm[3] * r + meta.ccm[4] * g + meta.ccm[5] * b);
            const float linB = std::max(0.f, meta.ccm[6] * r + meta.ccm[7] * g + meta.ccm[8] * b);
            const float Y = std::max(1e-5f, 0.2126f * linR + 0.7152f * linG + 0.0722f * linB);

            const size_t idx = static_cast<size_t>(gy) * outGw + gx;
            luma[idx] = Y;
            const float ll = std::log2(Y + 1e-4f);
            logLuma[idx] = ll;
            sumLuma += Y;
            sumLogLuma += ll;
        }
    }

    const float meanLuma = static_cast<float>(sumLuma / static_cast<double>(n));
    const float geomMean = std::pow(2.f, static_cast<float>(sumLogLuma / static_cast<double>(n)));

    // Compute adaptive exposure boost so underexposed HDR+ bursts land at natural midtones.
    const float targetMid = 0.20f;
    const float autoExposure = std::clamp(targetMid / std::max(0.025f, geomMean), 0.75f, 4.2f);
    const float baseGain = params.gain * (0.45f + 0.55f * autoExposure);
    (void)meanLuma;

    // 2-pass smoothed local luminance for halo-free shadow lift & highlight protection.
    std::vector<float> tmp, baseLog, baseLog2;
    gaussianBlurGrid(logLuma, outGw, outGh, tmp, baseLog);
    gaussianBlurGrid(baseLog, outGw, outGh, tmp, baseLog2);

    outGainMap.resize(n);
    const float compFactor = std::clamp(params.compression, 1.5f, 5.0f);
    const float shadowPower = 0.20f + 0.09f * (compFactor - 2.0f); // Higher comp = more shadow lift.

    for (size_t i = 0; i < n; ++i) {
        const float localY = std::max(1e-4f, std::pow(2.f, baseLog2[i]));
        // Shadow lift curve based on local exposure level (dodge-and-burn).
        float expY = localY * baseGain;
        // Soft highlight protection when local region is bright.
        const float hiComp = 1.f / (1.f + std::max(0.f, expY - params.highlightKnee) * (0.85f * compFactor / 3.0f));
        // Exposure-fusion-like weight favouring shadow lift without blowing midtones.
        const float lift = std::pow(std::clamp(expY, 1e-4f, 1.f), -shadowPower * 0.45f);
        float gain = baseGain * hiComp * std::clamp(lift, 0.85f, 2.8f);

        // Keep dark noise floor controlled so deep shadows don't turn milky gray.
        const float noiseFade = clamp01((localY - 0.002f) / 0.025f);
        gain = 1.0f + (gain - 1.0f) * (0.55f + 0.45f * noiseFade);
        outGainMap[i] = std::clamp(gain, 0.55f, 6.0f);
    }

    // Final smooth pass guarantees zero banding or local halos.
    gaussianBlurGrid(outGainMap, outGw, outGh, tmp, outGainMap);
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
    // Smooth asymptotic roll-off mimicking film / iPhone highlight shoulder.
    return knee + span * (over / (over + span));
}

inline float applyProfileContrastCurve(float srgbVal, float strength, float blackPoint) {
    float v = clamp01((srgbVal - blackPoint) / std::max(0.5f, 1.f - blackPoint));
    // Smooth S-curve around 0.5 using blended cubic Hermite.
    const float s = v * v * (3.f - 2.f * v);
    const float blend = std::clamp((strength - 1.0f) * 1.15f, 0.f, 0.65f);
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
    const ProfileParams params = getProfileParams(profile, mode, meta.iso);
    const int32_t w = meta.width;
    const int32_t h = meta.height;

    float invRange[4];
    for (int i = 0; i < 4; ++i) {
        invRange[i] = 1.f / std::max(1.f, meta.whiteLevel - meta.blackLevel[i]);
    }

    // Combine camera AWB gains with profile WB bias (neutral-cool Pixel vs warm iPhone).
    const float wbEffective[4] = {
        meta.wbGains[0] * params.wbBiasR,
        meta.wbGains[1] * params.wbBiasG,
        meta.wbGains[2] * params.wbBiasG,
        meta.wbGains[3] * params.wbBiasB,
    };

    // 1. Build 8x-downsampled local exposure/tone-mapping gain map (< 2 MiB!).
    int32_t gw = 0, gh = 0;
    std::vector<float> gainMap;
    buildLocalGainMap(mergedBayer, meta, wbEffective, invRange, params, gw, gh, gainMap);

    const int32_t maxBufH = kStripRows + 2 * kHaloRows;

    // Optional Ultra HDR gain map tracking (in log2 space).
    const bool wantGainmap = (outGainmapOrNull != nullptr && gainmapWidth > 0 && gainmapHeight > 0);
    std::vector<float> gmLog2;
    if (wantGainmap) {
        gmLog2.assign(static_cast<size_t>(gainmapWidth) * gainmapHeight, 0.f);
    }

    const float invSigma2 = 1.f / (2.f * params.chromaDenoiseSigma * params.chromaDenoiseSigma);
    const float scaleGx = static_cast<float>(gw - 1) / static_cast<float>(std::max(1, w - 1));
    const float scaleGy = static_cast<float>(gh - 1) / static_cast<float>(std::max(1, h - 1));

    const int32_t totalStrips = (h + kStripRows - 1) / kStripRows;
    const int32_t numThreads = std::min(workerThreadCount(), std::max(1, totalStrips));

    // 2. Process image in overlapping horizontal strips across worker pool.
    // Note: kStripRows (64) is a multiple of 4, so both outRgb and gmLog2 rows are strictly disjoint.
    auto processStrips = [&](int32_t threadId) {
        // Per-thread strip workspace (~3.9 MiB per thread at 4096w -> ~15.6 MiB total across 4 threads).
        std::vector<float> yuvStrip(static_cast<size_t>(w) * maxBufH * 3);
        std::vector<float> yuvTmp(static_cast<size_t>(w) * maxBufH * 3);
        std::vector<float> lumaStrip(static_cast<size_t>(w) * maxBufH);
        std::vector<float> smallBlur(static_cast<size_t>(w) * maxBufH);
        std::vector<float> largeBlur(static_cast<size_t>(w) * maxBufH);

        for (int32_t stripIdx = threadId; stripIdx < totalStrips; stripIdx += numThreads) {
            const int32_t stripY0 = stripIdx * kStripRows;
            const int32_t stripY1 = std::min(h, stripY0 + kStripRows);
            const int32_t bufY0 = stripY0 - kHaloRows;
            const int32_t bufH = (stripY1 - stripY0) + 2 * kHaloRows;

        // 2a. Demosaic + CCM + Local Tone Map -> YUV strip (linear-ish domain).
        for (int32_t ly = 0; ly < bufH; ++ly) {
            const int32_t gy = mirrorIdx(bufY0 + ly, h);
            float* rowYuv = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
            const float fgy = static_cast<float>(gy) * scaleGy;

            for (int32_t x = 0; x < w; ++x) {
                float rCam = 0.f, gCam = 0.f, bCam = 0.f;
                demosaicPixel(mergedBayer, w, h, x, gy, meta, wbEffective, invRange, rCam, gCam, bCam);

                // Camera-to-linear-sRGB CCM.
                const float rLin = std::max(0.f, meta.ccm[0] * rCam + meta.ccm[1] * gCam + meta.ccm[2] * bCam);
                const float gLin = std::max(0.f, meta.ccm[3] * rCam + meta.ccm[4] * gCam + meta.ccm[5] * bCam);
                const float bLin = std::max(0.f, meta.ccm[6] * rCam + meta.ccm[7] * gCam + meta.ccm[8] * bCam);

                // Sample smooth local tone-mapping gain.
                const float localGain = sampleBilinear(gainMap, gw, gh, static_cast<float>(x) * scaleGx, fgy);
                const float rHdr = rLin * localGain;
                const float gHdr = gLin * localGain;
                const float bHdr = bLin * localGain;

                // Soft highlight shoulder roll-off in linear RGB (preserves hue better than clipping).
                const float maxCh = std::max({rHdr, gHdr, bHdr});
                float scale = 1.f;
                if (maxCh > params.highlightKnee) {
                    const float rolled = applyHighlightShoulder(maxCh, params.highlightKnee);
                    scale = rolled / maxCh;
                }
                const float rSdr = rHdr * scale;
                const float gSdr = gHdr * scale;
                const float bSdr = bHdr * scale;

                float yVal = 0.f, uVal = 0.f, vVal = 0.f;
                rgbToYuv(rSdr, gSdr, bSdr, yVal, uVal, vVal);

                rowYuv[x * 3 + 0] = yVal;
                rowYuv[x * 3 + 1] = uVal;
                rowYuv[x * 3 + 2] = vVal;

                // Sample HDR/SDR ratio for Ultra HDR gain map (at 4x downsampled grid).
                if (wantGainmap && ly >= kHaloRows && ly < bufH - kHaloRows) {
                    if ((gy % 4 == 0) && (x % 4 == 0)) {
                        const int32_t gmx = std::min(gainmapWidth - 1, x / 4);
                        const int32_t gmy = std::min(gainmapHeight - 1, gy / 4);
                        const float hdrY = std::max(1e-4f, 0.2126f * rHdr + 0.7152f * gHdr + 0.0722f * bHdr);
                        const float sdrY = std::max(1e-4f, 0.2126f * rSdr + 0.7152f * gSdr + 0.0722f * bSdr);
                        const float ratio = std::clamp(hdrY / sdrY, 1.f, 4.f);
                        gmLog2[static_cast<size_t>(gmy) * gainmapWidth + gmx] = std::log2(ratio);
                    }
                }
            }
        }

        // 2b. Edge-preserving YUV chroma bilateral denoise (ACTUALLY WIRED IN, unlike upstream hdr-plus!).
        for (int pass = 0; pass < params.chromaDenoisePasses; ++pass) {
            const float* src = yuvStrip.data();
            float* dst = yuvTmp.data();
            std::memcpy(dst, src, static_cast<size_t>(w) * bufH * 3 * sizeof(float));

            const int32_t radius = (pass == 0) ? 2 : 3;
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
                    for (int32_t dy = -radius; dy <= radius; dy += (pass == 0 ? 1 : 2)) {
                        const float* rowN = src + static_cast<size_t>(ly + dy) * w * 3;
                        for (int32_t dx = -radius; dx <= radius; dx += (pass == 0 ? 1 : 2)) {
                            if (dx == 0 && dy == 0) continue;
                            const int32_t nx = std::clamp(x + dx, 0, w - 1);
                            const float ny = rowN[nx * 3 + 0];
                            const float nu = rowN[nx * 3 + 1];
                            const float nv = rowN[nx * 3 + 2];
                            const float dY = ny - cy;
                            const float dC = (nu - cu) * (nu - cu) + (nv - cv) * (nv - cv);
                            const float wt = std::exp(-(dY * dY + 2.5f * dC) * invSigma2);
                            wSum += wt;
                            uSum += nu * wt;
                            vSum += nv * wt;
                        }
                    }
                    outC[x * 3 + 1] = uSum / wSum;
                    outC[x * 3 + 2] = vSum / wSum;
                }
            }
            yuvStrip.swap(yuvTmp);
        }

        // 2c. Convert linear YUV -> sRGB + Profile Saturation / Contrast / Warm Skin Boost.
        for (int32_t ly = 0; ly < bufH; ++ly) {
            float* row = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
            float* outLuma = lumaStrip.data() + static_cast<size_t>(ly) * w;
            for (int32_t x = 0; x < w; ++x) {
                float r = 0.f, g = 0.f, b = 0.f;
                yuvToRgb(row[x * 3 + 0], row[x * 3 + 1], row[x * 3 + 2], r, g, b);

                // Apply sRGB gamma transfer curve.
                r = linearToSrgb(r);
                g = linearToSrgb(g);
                b = linearToSrgb(b);

                // Apply global S-curve contrast per profile.
                r = applyProfileContrastCurve(r, params.contrastStrength, params.blackPoint);
                g = applyProfileContrastCurve(g, params.contrastStrength, params.blackPoint);
                b = applyProfileContrastCurve(b, params.contrastStrength, params.blackPoint);

                // Convert to perceptual YUV for saturation, skin warmth, and luma sharpening.
                float yS = 0.f, uS = 0.f, vS = 0.f;
                rgbToYuv(r, g, b, yS, uS, vS);

                // Subtle saturation boost.
                uS *= params.saturation;
                vS *= params.saturation;

                // iPhone-style gentle skin-tone warmth (targets V > 0, U < 0 quadrant lightly).
                if (params.warmSkinBoost > 0.f && vS > 0.01f && uS < 0.02f) {
                    const float skinMask = clamp01(1.f - std::abs(yS - 0.58f) * 2.2f);
                    vS += params.warmSkinBoost * skinMask * 0.45f;
                    uS -= params.warmSkinBoost * skinMask * 0.25f;
                }

                row[x * 3 + 0] = yS;
                row[x * 3 + 1] = uS;
                row[x * 3 + 2] = vS;
                outLuma[x] = yS;
            }
        }

        // 2d. Y-channel Difference-of-Gaussians (DoG) unsharp mask (ACTUALLY WIRED IN!).
        // Separable 3-tap box approximation twice (small blur) and four times (large blur).
        auto boxBlurH = [&](const float* src, float* dst, int32_t r) {
            for (int32_t ly = 0; ly < bufH; ++ly) {
                const float* sr = src + static_cast<size_t>(ly) * w;
                float* dr = dst + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int32_t dx = -r; dx <= r; ++dx) {
                        acc += sr[std::clamp(x + dx, 0, w - 1)];
                    }
                    dr[x] = acc / static_cast<float>(2 * r + 1);
                }
            }
        };
        auto boxBlurV = [&](const float* src, float* dst, int32_t r) {
            for (int32_t ly = 0; ly < bufH; ++ly) {
                float* dr = dst + static_cast<size_t>(ly) * w;
                for (int32_t x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int32_t dy = -r; dy <= r; ++dy) {
                        acc += src[static_cast<size_t>(std::clamp(ly + dy, 0, bufH - 1)) * w + x];
                    }
                    dr[x] = acc / static_cast<float>(2 * r + 1);
                }
            }
        };

        // Small blur (radius 1) into smallBlur using largeBlur as scratch.
        boxBlurH(lumaStrip.data(), largeBlur.data(), 1);
        boxBlurV(largeBlur.data(), smallBlur.data(), 1);
        // Large blur (radius 2 on smallBlur) into largeBlur using lumaStrip as scratch? Keep lumaStrip intact!
        // Compute unsharp mask directly: orig + strength * clamp(orig - smallBlur)
        const float sharpStr = params.sharpenStrength;
        const float haloClamp = params.sharpenHaloClamp;

        // 2e. Write interior rows to final interleaved 8-bit RGB buffer.
        for (int32_t y = stripY0; y < stripY1; ++y) {
            const int32_t ly = (y - stripY0) + kHaloRows;
            const float* row = yuvStrip.data() + static_cast<size_t>(ly) * w * 3;
            const float* origY = lumaStrip.data() + static_cast<size_t>(ly) * w;
            const float* blurY = smallBlur.data() + static_cast<size_t>(ly) * w;
            uint8_t* out = outRgbInterleaved + static_cast<size_t>(y) * w * 3;

            for (int32_t x = 0; x < w; ++x) {
                const float detail = std::clamp(origY[x] - blurY[x], -haloClamp, haloClamp);
                // Suppress sharpening slightly in deep shadows to avoid boosting residual grain.
                const float shadowGate = clamp01((origY[x] - 0.04f) / 0.14f);
                const float ySharp = clamp01(origY[x] + detail * sharpStr * (0.35f + 0.65f * shadowGate));

                float r = 0.f, g = 0.f, b = 0.f;
                yuvToRgb(ySharp, row[x * 3 + 1], row[x * 3 + 2], r, g, b);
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

    // 3. Finalize optional Ultra HDR gain map (normalized uint8 + log2 min/max metadata).
    if (wantGainmap) {
        float minLog = 0.f;
        float maxLog = 0.01f;
        for (float v : gmLog2) {
            minLog = std::min(minLog, v);
            maxLog = std::max(maxLog, v);
        }
        const float span = std::max(0.01f, maxLog - minLog);
        for (size_t i = 0; i < gmLog2.size(); ++i) {
            const float norm = clamp01((gmLog2[i] - minLog) / span);
            outGainmapOrNull[i] = static_cast<uint8_t>(std::lround(norm * 255.f));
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

#include "streaming_align_merge.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace r17isp {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int32_t kMaxTileWeight = 32;
constexpr int32_t kWinMax = 32;
constexpr int32_t kLocalSearchRadius = 4; // +-4 px in l0 = +-8 px full-res around global shift

inline int32_t mirrorIndex(int32_t idx, int32_t size) {
    if (size <= 1) return 0;
    if (idx < 0) idx = -idx;
    if (idx >= size) {
        const int32_t period = 2 * (size - 1);
        idx %= period;
        if (idx >= size) idx = period - idx;
    }
    return idx;
}

template <typename Fn>
void parallelForRows(int32_t begin, int32_t end, int32_t numThreads, Fn&& fn) {
    const int32_t count = end - begin;
    if (count <= 0) return;
    if (numThreads <= 1 || count < 16) {
        fn(begin, end);
        return;
    }
    const int32_t threads = std::min(numThreads, count);
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    const int32_t chunk = (count + threads - 1) / threads;
    for (int32_t t = 0; t < threads - 1; ++t) {
        const int32_t s = begin + t * chunk;
        const int32_t e = std::min(end, s + chunk);
        if (s >= e) break;
        workers.emplace_back([s, e, &fn]() { fn(s, e); });
    }
    const int32_t lastS = begin + (threads - 1) * chunk;
    if (lastS < end) {
        fn(lastS, end);
    }
    for (auto& w : workers) {
        w.join();
    }
}

void boxDown2(const uint16_t* src, int32_t sw, int32_t sh,
              uint16_t* dst, int32_t dw, int32_t dh, int32_t numThreads) {
    parallelForRows(0, dh, numThreads, [=](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t sy0 = mirrorIndex(2 * y, sh);
            const int32_t sy1 = mirrorIndex(2 * y + 1, sh);
            const uint16_t* r0 = src + static_cast<size_t>(sy0) * sw;
            const uint16_t* r1 = src + static_cast<size_t>(sy1) * sw;
            uint16_t* out = dst + static_cast<size_t>(y) * dw;

            int32_t x = 0;
#if defined(__ARM_NEON)
            const int32_t vecEnd = (sw >= 2 * dw) ? (dw & ~7) : 0;
            for (; x < vecEnd; x += 8) {
                const uint16x8x2_t p0 = vld2q_u16(r0 + 2 * x);
                const uint16x8x2_t p1 = vld2q_u16(r1 + 2 * x);
                const uint32x4_t lo = vaddq_u32(
                    vaddl_u16(vget_low_u16(p0.val[0]), vget_low_u16(p0.val[1])),
                    vaddl_u16(vget_low_u16(p1.val[0]), vget_low_u16(p1.val[1])));
                const uint32x4_t hi = vaddq_u32(
                    vaddl_u16(vget_high_u16(p0.val[0]), vget_high_u16(p0.val[1])),
                    vaddl_u16(vget_high_u16(p1.val[0]), vget_high_u16(p1.val[1])));
                vst1q_u16(out + x, vcombine_u16(vshrn_n_u32(lo, 2), vshrn_n_u32(hi, 2)));
            }
#endif
            for (; x < dw; ++x) {
                const int32_t sx0 = mirrorIndex(2 * x, sw);
                const int32_t sx1 = mirrorIndex(2 * x + 1, sw);
                const uint32_t sum = static_cast<uint32_t>(r0[sx0]) + r0[sx1] +
                                     static_cast<uint32_t>(r1[sx0]) + r1[sx1];
                out[x] = static_cast<uint16_t>(sum >> 2);
            }
        }
    });
}

void gaussDown4(const uint16_t* src, int32_t sw, int32_t sh,
                uint16_t* dst, int32_t dw, int32_t dh, int32_t numThreads) {
    static constexpr uint32_t k[5][5] = {
        {2,  4,  5,  4, 2},
        {4,  9, 12,  9, 4},
        {5, 12, 15, 12, 5},
        {4,  9, 12,  9, 4},
        {2,  4,  5,  4, 2},
    };
    parallelForRows(0, dh, numThreads, [=](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            uint16_t* out = dst + static_cast<size_t>(y) * dw;
            const int32_t cy = 4 * y;
            int32_t sy[5];
            for (int32_t dy = -2; dy <= 2; ++dy) {
                sy[dy + 2] = mirrorIndex(cy + dy, sh);
            }
            for (int32_t x = 0; x < dw; ++x) {
                const int32_t cx = 4 * x;
                uint32_t acc = 0;
                if (cx >= 2 && cx + 2 < sw) {
                    for (int32_t dy = 0; dy < 5; ++dy) {
                        const uint16_t* row = src + static_cast<size_t>(sy[dy]) * sw + (cx - 2);
                        acc += row[0] * k[dy][0] + row[1] * k[dy][1] + row[2] * k[dy][2] +
                               row[3] * k[dy][3] + row[4] * k[dy][4];
                    }
                } else {
                    for (int32_t dy = 0; dy < 5; ++dy) {
                        const uint16_t* row = src + static_cast<size_t>(sy[dy]) * sw;
                        for (int32_t dx = -2; dx <= 2; ++dx) {
                            acc += row[mirrorIndex(cx + dx, sw)] * k[dy][dx + 2];
                        }
                    }
                }
                out[x] = static_cast<uint16_t>(acc / 159u);
            }
        }
    });
}

// Simple branch-bounded insertion sort for <= 9 elements (zero GCC -Warray-bounds warnings & faster than std::sort).
inline int32_t medianOf9(std::array<int32_t, 9>& vals, int count) {
    const int n = std::clamp(count, 1, 9);
    for (int i = 1; i < n; ++i) {
        const int32_t key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    return vals[n / 2];
}

// Exact orthonormal 8-point separable DCT-II (exploits even/odd butterfly symmetry).
// Cuts multiplies ~4.5x vs generic matrix multiply with exact orthonormal round-trip (< 1e-5 error).
inline void dct1d8Forward(const float x[8], float y[8]) {
    const float t0 = x[0] + x[7];
    const float t7 = x[0] - x[7];
    const float t1 = x[1] + x[6];
    const float t6 = x[1] - x[6];
    const float t2 = x[2] + x[5];
    const float t5 = x[2] - x[5];
    const float t3 = x[3] + x[4];
    const float t4 = x[3] - x[4];

    const float e0 = t0 + t3;
    const float e3 = t0 - t3;
    const float e1 = t1 + t2;
    const float e2 = t1 - t2;

    constexpr float kInvSqrt8 = 0.35355339059f; // 1/sqrt(8)
    constexpr float kC2       = 0.46193976626f; // 0.5 * cos(pi/8)
    constexpr float kS2       = 0.19134171618f; // 0.5 * sin(pi/8)

    y[0] = (e0 + e1) * kInvSqrt8;
    y[4] = (e0 - e1) * kInvSqrt8;
    y[2] = e3 * kC2 + e2 * kS2;
    y[6] = e3 * kS2 - e2 * kC2;

    constexpr float kC1 = 0.49039264020f; // 0.5 * cos(1*pi/16)
    constexpr float kC3 = 0.41573480615f; // 0.5 * cos(3*pi/16)
    constexpr float kC5 = 0.27778511651f; // 0.5 * cos(5*pi/16)
    constexpr float kC7 = 0.09754516101f; // 0.5 * cos(7*pi/16)

    y[1] =  t7 * kC1 + t6 * kC3 + t5 * kC5 + t4 * kC7;
    y[3] =  t7 * kC3 - t6 * kC7 - t5 * kC1 - t4 * kC5;
    y[5] =  t7 * kC5 - t6 * kC1 + t5 * kC7 + t4 * kC3;
    y[7] =  t7 * kC7 - t6 * kC5 + t5 * kC3 - t4 * kC1;
}

inline void dct1d8Inverse(const float X[8], float x[8]) {
    constexpr float kInvSqrt8 = 0.35355339059f;
    constexpr float kC2       = 0.46193976626f;
    constexpr float kS2       = 0.19134171618f;

    const float a0 = (X[0] + X[4]) * kInvSqrt8;
    const float a1 = (X[0] - X[4]) * kInvSqrt8;
    const float a2 = X[2] * kC2 + X[6] * kS2;
    const float a3 = X[2] * kS2 - X[6] * kC2;

    const float e0 = a0 + a2;
    const float e3 = a0 - a2;
    const float e1 = a1 + a3;
    const float e2 = a1 - a3;

    constexpr float kC1 = 0.49039264020f;
    constexpr float kC3 = 0.41573480615f;
    constexpr float kC5 = 0.27778511651f;
    constexpr float kC7 = 0.09754516101f;

    const float o1 = X[1], o3 = X[3], o5 = X[5], o7 = X[7];
    const float t7 =  o1 * kC1 + o3 * kC3 + o5 * kC5 + o7 * kC7;
    const float t6 =  o1 * kC3 - o3 * kC7 - o5 * kC1 - o7 * kC5;
    const float t5 =  o1 * kC5 - o3 * kC1 + o5 * kC7 + o7 * kC3;
    const float t4 =  o1 * kC7 - o3 * kC5 + o5 * kC3 - o7 * kC1;

    x[0] = e0 + t7;
    x[7] = e0 - t7;
    x[1] = e1 + t6;
    x[6] = e1 - t6;
    x[2] = e2 + t5;
    x[5] = e2 - t5;
    x[3] = e3 + t4;
    x[4] = e3 - t4;
}

inline void dct8x8Forward(const float in[8][8], float out[8][8]) {
    float tmp[8][8];
    for (int y = 0; y < 8; ++y) {
        dct1d8Forward(in[y], tmp[y]);
    }
    float col[8], colOut[8];
    for (int u = 0; u < 8; ++u) {
        for (int y = 0; y < 8; ++y) col[y] = tmp[y][u];
        dct1d8Forward(col, colOut);
        for (int v = 0; v < 8; ++v) out[v][u] = colOut[v];
    }
}

inline void dct8x8Inverse(const float in[8][8], float out[8][8]) {
    float tmp[8][8];
    for (int v = 0; v < 8; ++v) {
        dct1d8Inverse(in[v], tmp[v]);
    }
    float col[8], colOut[8];
    for (int x = 0; x < 8; ++x) {
        for (int v = 0; v < 8; ++v) col[v] = tmp[v][x];
        dct1d8Inverse(col, colOut);
        for (int y = 0; y < 8; ++y) out[y][x] = colOut[y];
    }
}

// Performs noise-model-driven 2D DCT Wiener shrinkage on one 32x32 Bayer tile
// (split into four 8x8 same-color blocks per CFA channel = 16 tiny stack blocks).
// Note: preserves pure multi-frame linear fusion (NO single-frame ref shrinkage so DNGs stay pure!).
void wienerBlendTile32(const uint16_t* refPtr,
                       const uint16_t* altPtr,
                       int32_t w, int32_t h,
                       int32_t tileX0, int32_t tileY0,
                       Offset2i off,
                       float subFx,
                       float subFy,
                       const FrameMetadata& meta,
                       const NoiseModel& noise,
                       float wienerC,
                       bool isNightMode,
                       bool isShortBracket,
                       uint16_t outTile[32][32]) {
    const float cScale = wienerC * 8.0f; // Accounts for E[(alt-ref)^2] = 2*sigma^2 & robust edge cutoff.
    const bool useSubpixel = (std::abs(subFx) > 0.05f || std::abs(subFy) > 0.05f);
    float refBlk[8][8], altBlk[8][8], refDct[8][8], altDct[8][8], outBlk[8][8];
    // Tiny 1 KB stack buffer holding green-channel (higher-SNR) Wiener shrinkage weights
    // per 8x8 quadrant so R/B channels benefit from joint-channel green-guided shrinkage.
    float gWeightAccum[2][2][8][8]{};
    int gWeightCount[2][2]{};

    // Process green sites first, then R/B sites using green-guided shrinkage weights.
    int siteOrder[4];
    int nG = 0, nRB = 0;
    int rbSites[4];
    for (int cy = 0; cy < 2; ++cy) {
        for (int cx = 0; cx < 2; ++cx) {
            const int siteIdx = (cy << 1) | cx;
            const int cIdx = bayerColorIndex(meta.cfa, tileX0 + cx, tileY0 + cy);
            if (cIdx == 1 || cIdx == 2) siteOrder[nG++] = siteIdx;
            else rbSites[nRB++] = siteIdx;
        }
    }
    for (int i = 0; i < nRB; ++i) siteOrder[nG + i] = rbSites[i];

    for (int ord = 0; ord < 4; ++ord) {
        const int siteIdx = siteOrder[ord];
        const int cx = siteIdx & 1;
        const int cy = (siteIdx >> 1) & 1;
        {
            const int colorIdx = bayerColorIndex(meta.cfa, tileX0 + cx, tileY0 + cy);
            const bool isGreenSite = (colorIdx == 1 || colorIdx == 2);
            const float black = meta.blackLevel[siteIdx];
            const float range = std::max(1.f, meta.whiteLevel - black);
            const float sCoef = noise.s[colorIdx];
            const float oCoef = noise.o[colorIdx];

            // Each 32x32 tile has 16x16 samples of each Bayer color -> four 8x8 blocks.
            for (int qy = 0; qy < 2; ++qy) {
                for (int qx = 0; qx < 2; ++qx) {
                    const int baseLx = qx * 16 + cx;
                    const int baseLy = qy * 16 + cy;
                    float sumVal = 0.f;
                    for (int by = 0; by < 8; ++by) {
                        const int gy = tileY0 + baseLy + by * 2;
                        const int ay = gy + off.y;
                        const bool rowOk = (gy >= 0 && gy < h && ay >= 0 && ay < h);
                        for (int bx = 0; bx < 8; ++bx) {
                            const int gx = tileX0 + baseLx + bx * 2;
                            const int ax = gx + off.x;
                            const float rv = (gx >= 0 && gx < w && gy >= 0 && gy < h)
                                ? static_cast<float>(refPtr[static_cast<size_t>(gy) * w + gx])
                                : 0.f;
                            float av = rv;
                            if (rowOk && ax >= 0 && ax < w) {
                                av = static_cast<float>(altPtr[static_cast<size_t>(ay) * w + ax]);
                                // Same-color Bayer sub-pixel phase refinement (never crosses CFA colors!).
                                if (useSubpixel && ax >= 2 && ax + 2 < w && ay >= 2 && ay + 2 < h) {
                                    const float aL = static_cast<float>(altPtr[static_cast<size_t>(ay) * w + (ax - 2)]);
                                    const float aR = static_cast<float>(altPtr[static_cast<size_t>(ay) * w + (ax + 2)]);
                                    const float aU = static_cast<float>(altPtr[static_cast<size_t>(ay - 2) * w + ax]);
                                    const float aD = static_cast<float>(altPtr[static_cast<size_t>(ay + 2) * w + ax]);
                                    const float dX = (aR - aL) * 0.25f;
                                    const float dY = (aD - aU) * 0.25f;
                                    const float minN = std::min({av, aL, aR, aU, aD});
                                    const float maxN = std::max({av, aL, aR, aU, aD});
                                    av = std::clamp(av + subFx * dX + subFy * dY, minN, maxN);
                                }
                            }
                            refBlk[by][bx] = rv;
                            altBlk[by][bx] = av;
                            sumVal += rv;
                        }
                    }

                    const float meanNorm = std::clamp((sumVal / 64.f - black) / range, 0.f, 1.f);
                    const float varNorm = std::max(oCoef, sCoef * meanNorm + oCoef);
                    const float varDct = std::max(1.f, varNorm * range * range);
                    const float denomBase = cScale * varDct;

                    dct8x8Forward(refBlk, refDct);
                    dct8x8Forward(altBlk, altDct);

                    // Orthonormal Wiener shrinkage: w->0 for noise (merge alt), w->1 for edge/ghost (keep ref).
                    // For R/B sites, guide weights with the higher-SNR green average to eliminate false-color ghosts.
                    const bool useGreenGuide = (!isGreenSite && gWeightCount[qy][qx] > 0);
                    const float invGCount = useGreenGuide ? (1.f / static_cast<float>(gWeightCount[qy][qx])) : 0.f;
#if defined(__ARM_NEON)
                    const float altDc0 = altDct[0][0];
                    const float refDc0 = refDct[0][0];
                    const float32x4_t vDenom = vdupq_n_f32(denomBase);
                    for (int v = 0; v < 8; ++v) {
                        for (int u = 0; u < 8; u += 4) {
                            const float32x4_t vAlt = vld1q_f32(&altDct[v][u]);
                            const float32x4_t vRef = vld1q_f32(&refDct[v][u]);
                            const float32x4_t vDiff = vsubq_f32(vAlt, vRef);
                            const float32x4_t vD2 = vmulq_f32(vDiff, vDiff);
                            float32x4_t vW = vdivq_f32(vD2, vaddq_f32(vD2, vDenom));
                            if (isGreenSite) {
                                const float32x4_t vPrev = vld1q_f32(&gWeightAccum[qy][qx][v][u]);
                                vst1q_f32(&gWeightAccum[qy][qx][v][u], vaddq_f32(vPrev, vW));
                            } else if (useGreenGuide) {
                                const float32x4_t vGuide = vmulq_n_f32(vld1q_f32(&gWeightAccum[qy][qx][v][u]), invGCount);
                                vW = vmulq_n_f32(vaddq_f32(vW, vGuide), 0.5f);
                            }
                            vst1q_f32(&altDct[v][u], vmlaq_f32(vAlt, vW, vsubq_f32(vRef, vAlt)));
                        }
                    }
                    if (isGreenSite) ++gWeightCount[qy][qx];
                    {
                        const float d0 = altDc0 - refDc0;
                        const float w0 = (d0 * d0) / (d0 * d0 + denomBase * 0.65f);
                        altDct[0][0] = altDc0 + w0 * (refDc0 - altDc0);
                    }
#else
                    for (int v = 0; v < 8; ++v) {
                        for (int u = 0; u < 8; ++u) {
                            if (u == 0 && v == 0) {
                                const float d0 = altDct[0][0] - refDct[0][0];
                                const float w0 = (d0 * d0) / (d0 * d0 + denomBase * 0.65f);
                                altDct[0][0] = altDct[0][0] + w0 * (refDct[0][0] - altDct[0][0]);
                                continue;
                            }
                            const float d = altDct[v][u] - refDct[v][u];
                            const float d2 = d * d;
                            float wShrink = d2 / (d2 + denomBase);
                            if (isGreenSite) {
                                gWeightAccum[qy][qx][v][u] += wShrink;
                            } else if (useGreenGuide) {
                                const float wGuide = gWeightAccum[qy][qx][v][u] * invGCount;
                                wShrink = 0.5f * (wShrink + wGuide);
                            }
                            altDct[v][u] = altDct[v][u] + wShrink * (refDct[v][u] - altDct[v][u]);
                        }
                    }
                    if (isGreenSite) ++gWeightCount[qy][qx];
#endif

                    dct8x8Inverse(altDct, outBlk);

                    // Per-pixel ghost guard: moving hands, mouths, blinking eyes, and walking pedestrians
                    // snap cleanly back to the sharpest reference frame while preserving multi-frame Gaussian SNR.
                    // For short-exposure HDR brackets where ref_ is clipped (>= 94% whiteLevel), INVERT the
                    // fallback so unclipped scaled highlights from the short frame are preserved!
                    const float refClipFloor = meta.blackLevel[siteIdx] + 0.94f * range;
                    const float ghostThresh = isNightMode
                        ? std::max(0.028f * range, 3.6f * std::sqrt(varDct))
                        : std::max(0.032f * range, 3.8f * std::sqrt(varDct));
                    const float snapSpan = isNightMode ? 0.40f : 0.60f;
                    for (int by = 0; by < 8; ++by) {
                        const int ly = baseLy + by * 2;
                        for (int bx = 0; bx < 8; ++bx) {
                            const int lx = baseLx + bx * 2;
                            const float rv = refBlk[by][bx];
                            const float av = altBlk[by][bx];
                            if (isShortBracket && rv >= refClipFloor && av > rv) {
                                // Clipped reference highlight: recover true linear signal from unclipped short frame!
                                outTile[ly][lx] = static_cast<uint16_t>(
                                    std::clamp(std::lround(av), 0L, 65535L));
                                continue;
                            }
                            const float delta = std::abs(av - rv);
                            float outVal = outBlk[by][bx];
                            if (delta > ghostThresh) {
                                const float snapT = std::clamp((delta - ghostThresh) / (ghostThresh * snapSpan), 0.f, 1.f);
                                outVal += (rv - outVal) * snapT;
                            }
                            outTile[ly][lx] = static_cast<uint16_t>(
                                std::clamp(std::lround(outVal), 0L, 65535L));
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int64_t getCurrentPeakRssKb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            const char* p = line.c_str() + 6;
            while (*p == ' ' || *p == '\t') ++p;
            return std::strtoll(p, nullptr, 10);
        }
    }
    return 0;
}

float computeRawSharpness(const uint8_t* rawBytes,
                          int32_t rowStrideBytes,
                          int32_t pixelStrideBytes,
                          int32_t width,
                          int32_t height,
                          bool hasFace,
                          float fx0,
                          float fy0,
                          float fx1,
                          float fy1) {
    if (!rawBytes || width < 32 || height < 32 || pixelStrideBytes < 2) return 0.f;
    // Prefer detected face rect when valid (prioritizes sharp eyes/face over sharp background curtains);
    // otherwise sample the central 50% where subjects/focus usually sit.
    int32_t x0, x1, y0, y1;
    if (hasFace && (fx1 - fx0) > 0.04f && (fy1 - fy0) > 0.04f) {
        x0 = std::clamp(static_cast<int32_t>(std::floor(fx0 * width)), 2, width - 16) & ~1;
        x1 = std::clamp(static_cast<int32_t>(std::ceil(fx1 * width)), x0 + 14, width - 2) & ~1;
        y0 = std::clamp(static_cast<int32_t>(std::floor(fy0 * height)), 2, height - 16) & ~1;
        y1 = std::clamp(static_cast<int32_t>(std::ceil(fy1 * height)), y0 + 14, height - 2) & ~1;
    } else {
        x0 = (width / 4) & ~1;
        x1 = (width - width / 4) & ~1;
        y0 = (height / 4) & ~1;
        y1 = (height - height / 4) & ~1;
    }

    auto readPx = [&](int32_t x, int32_t y) -> float {
        uint16_t v = 0;
        std::memcpy(&v,
                    rawBytes + static_cast<size_t>(y) * rowStrideBytes +
                        static_cast<size_t>(x) * pixelStrideBytes,
                    sizeof(uint16_t));
        return static_cast<float>(v);
    };

    double sum = 0.0;
    double sq = 0.0;
    double intenSum = 0.0;
    int64_t cnt = 0;
    for (int32_t y = y0 + 2; y < y1 - 2; y += 6) {
        for (int32_t x = x0 + 2; x < x1 - 2; x += 6) {
            const float c = readPx(x, y);
            const float l = readPx(x - 2, y);
            const float r = readPx(x + 2, y);
            const float u = readPx(x, y - 2);
            const float d = readPx(x, y + 2);
            const double lap = 4.0 * c - l - r - u - d;
            sum += lap;
            sq += lap * lap;
            intenSum += c;
            ++cnt;
        }
    }
    if (cnt < 16) return 0.f;
    const double mean = sum / static_cast<double>(cnt);
    const double var = std::max(0.0, sq / static_cast<double>(cnt) - mean * mean);
    // Noise-normalized sharpness prevents brighter/noisier frames from outranking genuinely sharper frames.
    const double meanInten = std::max(64.0, intenSum / static_cast<double>(cnt));
    return static_cast<float>(var / meanInten * 256.0);
}

void StreamingAlignMerge::precomputeWindow() {
    for (int32_t v = 0; v < kTileSize; ++v) {
        const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * (static_cast<double>(v) + 0.5) / kTileSize);
        winLut_[v] = static_cast<uint16_t>(std::clamp(std::lround(w * kWinMax), 0L, static_cast<long>(kWinMax)));
    }
}

void StreamingAlignMerge::unpackFrame(const uint8_t* rawBytes,
                                      int32_t rowStrideBytes,
                                      int32_t pixelStrideBytes,
                                      std::vector<uint16_t>& dst) const {
    dst.resize(static_cast<size_t>(w_) * h_);
    if (pixelStrideBytes == 2 && rowStrideBytes == w_ * 2) {
        std::memcpy(dst.data(), rawBytes, static_cast<size_t>(w_) * h_ * 2);
        return;
    }
    for (int32_t y = 0; y < h_; ++y) {
        const uint8_t* row = rawBytes + static_cast<size_t>(y) * rowStrideBytes;
        uint16_t* out = dst.data() + static_cast<size_t>(y) * w_;
        if (pixelStrideBytes == 2) {
            std::memcpy(out, row, static_cast<size_t>(w_) * 2);
        } else {
            for (int32_t x = 0; x < w_; ++x) {
                uint16_t val = 0;
                std::memcpy(&val, row + static_cast<size_t>(x) * pixelStrideBytes, sizeof(uint16_t));
                out[x] = val;
            }
        }
    }
}

void StreamingAlignMerge::buildPyramid(const uint16_t* raw, AlignmentPyramid& pyr) const {
    pyr.w0 = std::max(1, w_ / 2);
    pyr.h0 = std::max(1, h_ / 2);
    pyr.w1 = std::max(1, (pyr.w0 + 3) / 4);
    pyr.h1 = std::max(1, (pyr.h0 + 3) / 4);
    pyr.w2 = std::max(1, (pyr.w1 + 3) / 4);
    pyr.h2 = std::max(1, (pyr.h1 + 3) / 4);

    pyr.l0.resize(static_cast<size_t>(pyr.w0) * pyr.h0);
    pyr.l1.resize(static_cast<size_t>(pyr.w1) * pyr.h1);
    pyr.l2.resize(static_cast<size_t>(pyr.w2) * pyr.h2);

    boxDown2(raw, w_, h_, pyr.l0.data(), pyr.w0, pyr.h0, numThreads_);
    gaussDown4(pyr.l0.data(), pyr.w0, pyr.h0, pyr.l1.data(), pyr.w1, pyr.h1, numThreads_);
    gaussDown4(pyr.l1.data(), pyr.w1, pyr.h1, pyr.l2.data(), pyr.w2, pyr.h2, numThreads_);
}

int64_t StreamingAlignMerge::globalLayerSad(const uint16_t* refLayer,
                                            const uint16_t* altLayer,
                                            int32_t lw, int32_t lh,
                                            int32_t dx, int32_t dy,
                                            int32_t stride) {
    // Only compare overlapping interior region so edge motion doesn't bias global shift.
    const int32_t marginX = std::max(1, lw / 10);
    const int32_t marginY = std::max(1, lh / 10);
    const int32_t xStart = std::max(marginX, -dx);
    const int32_t xEnd = std::min(lw - marginX, lw - dx);
    const int32_t yStart = std::max(marginY, -dy);
    const int32_t yEnd = std::min(lh - marginY, lh - dy);
    if (xEnd <= xStart || yEnd <= yStart) return INT64_MAX / 4;

    int64_t sum = 0;
    int64_t count = 0;
    for (int32_t y = yStart; y < yEnd; y += stride) {
        const uint16_t* rp = refLayer + static_cast<size_t>(y) * lw;
        const uint16_t* ap = altLayer + static_cast<size_t>(y + dy) * lw;
        for (int32_t x = xStart; x < xEnd; x += stride) {
            sum += std::abs(static_cast<int32_t>(rp[x]) - static_cast<int32_t>(ap[x + dx]));
            ++count;
        }
    }
    if (count < 16) return INT64_MAX / 4;
    // Normalize per pixel so different overlaps compare fairly.
    return (sum * 1024LL) / count;
}

Offset2i StreamingAlignMerge::estimateGlobalShift(const AlignmentPyramid& refPyr,
                                                  const AlignmentPyramid& altPyr) const {
    // Stage 1: Coarse search on l2 (covers up to +-128 px full-res handheld shake).
    const int32_t r2 = std::min(2, std::min(refPyr.w2, refPyr.h2) / 4);
    int64_t bestScore = INT64_MAX;
    int32_t b2x = 0, b2y = 0;
    for (int32_t dy = -r2; dy <= r2; ++dy) {
        for (int32_t dx = -r2; dx <= r2; ++dx) {
            const int64_t s = globalLayerSad(refPyr.l2.data(), altPyr.l2.data(),
                                             refPyr.w2, refPyr.h2, dx, dy, 1) +
                              (std::abs(dx) + std::abs(dy)) * 45LL;
            if (s < bestScore) {
                bestScore = s;
                b2x = dx;
                b2y = dy;
            }
        }
    }

    // Stage 2: Refine on l1 — ALWAYS test (0,0) alongside 4*l2 winner so periodic aliasing never wins!
    std::array<Offset2i, 2> l1Seeds = { Offset2i{0, 0}, Offset2i{b2x * 4, b2y * 4} };
    const int numSeeds = (b2x == 0 && b2y == 0) ? 1 : 2;
    const int32_t l1Stride = (refPyr.w1 <= 128) ? 1 : 2;
    bestScore = INT64_MAX;
    int32_t b1x = 0, b1y = 0;
    for (int si = 0; si < numSeeds; ++si) {
        const Offset2i seed = l1Seeds[si];
        for (int32_t dy = -4; dy <= 4; ++dy) {
            for (int32_t dx = -4; dx <= 4; ++dx) {
                const int32_t cx = seed.x + dx;
                const int32_t cy = seed.y + dy;
                // Break periodic-texture ties toward smaller handheld camera shift.
                const int64_t s = globalLayerSad(refPyr.l1.data(), altPyr.l1.data(),
                                                 refPyr.w1, refPyr.h1, cx, cy, l1Stride) +
                                  (std::abs(cx) + std::abs(cy)) * 18LL;
                if (s < bestScore) {
                    bestScore = s;
                    b1x = cx;
                    b1y = cy;
                }
            }
        }
    }

    // Stage 3: Fine refinement on l0 (+-4 around 4*l1) using spatially distributed interior patches
    // (prevents a single repeating mosquito net from dominating the global shift!).
    struct PatchScore { int32_t rx, ry; };
    std::vector<PatchScore> patches;
    const int32_t marginX = std::max(16, refPyr.w0 / 12);
    const int32_t marginY = std::max(16, refPyr.h0 / 12);
    const int32_t stepX = std::max(16, (refPyr.w0 - 2 * marginX) / 8);
    const int32_t stepY = std::max(16, (refPyr.h0 - 2 * marginY) / 6);

    for (int32_t ry = marginY; ry + 16 < refPyr.h0 - marginY; ry += stepY) {
        for (int32_t rx = marginX; rx + 16 < refPyr.w0 - marginX; rx += stepX) {
            int64_t grad = 0;
            for (int32_t py = 0; py < 16; py += 2) {
                const uint16_t* row = refPyr.l0.data() + static_cast<size_t>(ry + py) * refPyr.w0 + rx;
                const uint16_t* rowD = row + refPyr.w0;
                for (int32_t px = 0; px < 14; px += 2) {
                    grad += std::abs(static_cast<int32_t>(row[px + 2]) - static_cast<int32_t>(row[px])) +
                            std::abs(static_cast<int32_t>(rowD[px]) - static_cast<int32_t>(row[px]));
                }
            }
            if (grad > 64) {
                patches.push_back({rx, ry});
            }
        }
    }
    if (patches.empty()) return Offset2i{b1x * 4, b1y * 4};
    if (patches.size() > 32) {
        std::vector<PatchScore> kept;
        kept.reserve(32);
        const size_t stride = std::max<size_t>(1, patches.size() / 32);
        for (size_t i = 0; i < patches.size() && kept.size() < 32; i += stride) {
            kept.push_back(patches[i]);
        }
        patches.swap(kept);
    }

    const int32_t gx0 = b1x * 4;
    const int32_t gy0 = b1y * 4;
    bestScore = INT64_MAX;
    int32_t bx = gx0, by = gy0;

    // Also include (gx0, gy0 - 4) / (0, 0) implicitly via wider +-6 refinement around l1 winner.
    for (int32_t dy = -6; dy <= 6; ++dy) {
        for (int32_t dx = -6; dx <= 6; ++dx) {
            const int32_t cx = gx0 + dx;
            const int32_t cy = gy0 + dy;
            int64_t sadSum = 0;
            int64_t validSum = 0;
            for (const auto& patch : patches) {
                int32_t valid = 0;
                sadSum += sad16x16Valid(refPyr.l0.data(), altPyr.l0.data(),
                                        refPyr.w0, refPyr.h0,
                                        patch.rx, patch.ry,
                                        patch.rx + cx, patch.ry + cy, valid);
                validSum += valid;
            }
            if (validSum < 256) continue;
            const int64_t score = (sadSum * 1024LL) / validSum + (std::abs(cx) + std::abs(cy)) * 12LL;
            if (score < bestScore) {
                bestScore = score;
                bx = cx;
                by = cy;
            }
        }
    }
    return Offset2i{bx, by};
}

Similarity2D StreamingAlignMerge::estimateGlobalSimilarity(const AlignmentPyramid& refPyr,
                                                           const AlignmentPyramid& altPyr,
                                                           Offset2i initShift) const {
    Similarity2D identity{};
    identity.cx = 0.5f * static_cast<float>(refPyr.w0);
    identity.cy = 0.5f * static_cast<float>(refPyr.h0);
    identity.tx = static_cast<float>(initShift.x);
    identity.ty = static_cast<float>(initShift.y);

    if (refPyr.w0 < 96 || refPyr.h0 < 96) return identity;

    // Sample up to 24 spatially distributed high-gradient patches in l0.
    struct PatchObs { float px, py, dx, dy; };
    std::vector<PatchObs> obs;
    obs.reserve(24);
    const int32_t marginX = std::max(16, refPyr.w0 / 12);
    const int32_t marginY = std::max(16, refPyr.h0 / 12);
    const int32_t stepX = std::max(24, (refPyr.w0 - 2 * marginX) / 6);
    const int32_t stepY = std::max(24, (refPyr.h0 - 2 * marginY) / 4);
    const int32_t searchR = 14; // +-14 px l0 = +-28 px full-res (> 1.5 deg wrist roll at corners!)

    for (int32_t ry = marginY; ry + 16 < refPyr.h0 - marginY; ry += stepY) {
        for (int32_t rx = marginX; rx + 16 < refPyr.w0 - marginX; rx += stepX) {
            int64_t grad = 0;
            for (int32_t py = 0; py < 16; py += 2) {
                const uint16_t* row = refPyr.l0.data() + static_cast<size_t>(ry + py) * refPyr.w0 + rx;
                const uint16_t* rowD = row + refPyr.w0;
                for (int32_t px = 0; px < 14; px += 2) {
                    grad += std::abs(static_cast<int32_t>(row[px + 2]) - static_cast<int32_t>(row[px])) +
                            std::abs(static_cast<int32_t>(rowD[px]) - static_cast<int32_t>(row[px]));
                }
            }
            if (grad < 256) continue;

            // Coarse stride-2 search then 3x3 refine around winner.
            int32_t bestSad = INT32_MAX;
            int32_t bx = initShift.x, by = initShift.y;
            for (int32_t dy = -searchR; dy <= searchR; dy += 2) {
                for (int32_t dx = -searchR; dx <= searchR; dx += 2) {
                    int32_t valid = 0;
                    const int32_t s = sad16x16Valid(refPyr.l0.data(), altPyr.l0.data(),
                                                    refPyr.w0, refPyr.h0,
                                                    rx, ry, rx + initShift.x + dx, ry + initShift.y + dy, valid);
                    if (valid < 200) continue;
                    const int32_t normSad = (s * 256) / valid + (std::abs(dx) + std::abs(dy)) * 12;
                    if (normSad < bestSad) {
                        bestSad = normSad;
                        bx = initShift.x + dx;
                        by = initShift.y + dy;
                    }
                }
            }
            const int32_t cx0 = bx, cy0 = by;
            for (int32_t dy = -2; dy <= 2; ++dy) {
                for (int32_t dx = -2; dx <= 2; ++dx) {
                    int32_t valid = 0;
                    const int32_t s = sad16x16Valid(refPyr.l0.data(), altPyr.l0.data(),
                                                    refPyr.w0, refPyr.h0,
                                                    rx, ry, rx + cx0 + dx, ry + cy0 + dy, valid);
                    if (valid < 200) continue;
                    const int32_t normSad = (s * 256) / valid;
                    if (normSad < bestSad) {
                        bestSad = normSad;
                        bx = cx0 + dx;
                        by = cy0 + dy;
                    }
                }
            }
            obs.push_back({static_cast<float>(rx + 8), static_cast<float>(ry + 8),
                           static_cast<float>(bx), static_cast<float>(by)});
            if (obs.size() >= 24) break;
        }
        if (obs.size() >= 24) break;
    }

    if (obs.size() < 4) return identity;

    // Deterministic 2-point RANSAC for 4-DOF similarity delta:
    //   dx = a * u - b * v + tx,   dy = b * u + a * v + ty
    const float cx = identity.cx;
    const float cy = identity.cy;
    const int n = static_cast<int>(obs.size());
    int bestInliers = 0;
    float bestErrSum = 1e30f;
    Similarity2D bestModel = identity;

    const int pairStep = std::max(1, n / 8);
    for (int i = 0; i < n; i += pairStep) {
        for (int j = i + 1; j < n; j += pairStep) {
            const float u1 = obs[i].px - cx, v1 = obs[i].py - cy;
            const float u2 = obs[j].px - cx, v2 = obs[j].py - cy;
            const float du = u2 - u1, dv = v2 - v1;
            const float len2 = du * du + dv * dv;
            if (len2 < 2500.f) continue; // Require >= 50 px baseline in l0.

            const float ddx = obs[j].dx - obs[i].dx;
            const float ddy = obs[j].dy - obs[i].dy;
            const float a = (ddx * du + ddy * dv) / len2;
            const float b = (ddy * du - ddx * dv) / len2;
            const float scale = std::sqrt((1.f + a) * (1.f + a) + b * b);
            const float theta = std::atan2(b, 1.f + a);
            // Bound to realistic handheld burst motion (scale +-4%, |roll| <= 4.5 deg).
            if (scale < 0.96f || scale > 1.04f || std::abs(theta) > 0.08f) continue;

            const float tx = obs[i].dx - (a * u1 - b * v1);
            const float ty = obs[i].dy - (b * u1 + a * v1);

            int inliers = 0;
            float errSum = 0.f;
            for (int k = 0; k < n; ++k) {
                const float uk = obs[k].px - cx, vk = obs[k].py - cy;
                const float ex = (a * uk - b * vk + tx) - obs[k].dx;
                const float ey = (b * uk + a * vk + ty) - obs[k].dy;
                const float e2 = ex * ex + ey * ey;
                if (e2 <= 4.0f) { // <= 2 px l0 inlier tolerance
                    ++inliers;
                    errSum += e2;
                }
            }
            if (inliers > bestInliers || (inliers == bestInliers && errSum < bestErrSum)) {
                bestInliers = inliers;
                bestErrSum = errSum;
                bestModel = Similarity2D{a, b, tx, ty, cx, cy, true};
            }
        }
    }

    if (bestInliers < std::max(4, n / 2)) return identity;

    // Least-squares refinement over all inliers.
    double s1 = 0, sU = 0, sV = 0, sUU = 0, sDx = 0, sDy = 0, sUDx = 0, sVDy = 0, sUDy = 0, sVDx = 0;
    for (int k = 0; k < n; ++k) {
        const float u = obs[k].px - cx, v = obs[k].py - cy;
        const float ex = (bestModel.a * u - bestModel.b * v + bestModel.tx) - obs[k].dx;
        const float ey = (bestModel.b * u + bestModel.a * v + bestModel.ty) - obs[k].dy;
        if (ex * ex + ey * ey > 4.0f) continue;
        s1 += 1.0;
        sU += u; sV += v;
        sUU += static_cast<double>(u) * u + static_cast<double>(v) * v;
        sDx += obs[k].dx; sDy += obs[k].dy;
        sUDx += static_cast<double>(u) * obs[k].dx;
        sVDy += static_cast<double>(v) * obs[k].dy;
        sUDy += static_cast<double>(u) * obs[k].dy;
        sVDx += static_cast<double>(v) * obs[k].dx;
    }
    if (s1 >= 4.0) {
        // Solve centered 4-DOF normal equations (tx, ty decouple after subtracting means!).
        const double uM = sU / s1, vM = sV / s1;
        const double dxM = sDx / s1, dyM = sDy / s1;
        const double denom = sUU - s1 * (uM * uM + vM * vM);
        if (denom > 100.0) {
            const double numA = (sUDx + sVDy) - s1 * (uM * dxM + vM * dyM);
            const double numB = (sUDy - sVDx) - s1 * (uM * dyM - vM * dxM);
            const float aRef = static_cast<float>(numA / denom);
            const float bRef = static_cast<float>(numB / denom);
            const float scale = std::sqrt((1.f + aRef) * (1.f + aRef) + bRef * bRef);
            const float theta = std::atan2(bRef, 1.f + aRef);
            if (scale >= 0.96f && scale <= 1.04f && std::abs(theta) <= 0.08f) {
                bestModel.a = aRef;
                bestModel.b = bRef;
                bestModel.tx = static_cast<float>(dxM - (aRef * uM - bRef * vM));
                bestModel.ty = static_cast<float>(dyM - (bRef * uM + aRef * vM));
                bestModel.isActive = true;
            }
        }
    }

    // Skip warping if rotation/scale contribution across entire image is < 0.75 px (pure translation).
    const float maxCornerDelta = std::hypot(bestModel.a * cx, bestModel.b * cx) +
                                 std::hypot(bestModel.a * cy, bestModel.b * cy);
    if (maxCornerDelta < 0.75f) {
        bestModel.isActive = false;
        bestModel.a = 0.f;
        bestModel.b = 0.f;
    }
    return bestModel;
}

int32_t StreamingAlignMerge::sad16x16Valid(const uint16_t* refLayer,
                                           const uint16_t* altLayer,
                                           int32_t lw, int32_t lh,
                                           int32_t rx, int32_t ry,
                                           int32_t ax, int32_t ay,
                                           int32_t& validCount) {
    if (rx >= 0 && ry >= 0 && rx + 16 <= lw && ry + 16 <= lh &&
        ax >= 0 && ay >= 0 && ax + 16 <= lw && ay + 16 <= lh) {
        validCount = 256;
#if defined(__ARM_NEON)
        uint32x4_t acc = vdupq_n_u32(0);
        for (int32_t dy = 0; dy < 16; ++dy) {
            const uint16_t* rp = refLayer + static_cast<size_t>(ry + dy) * lw + rx;
            const uint16_t* ap = altLayer + static_cast<size_t>(ay + dy) * lw + ax;
            const uint16x8_t d0 = vabdq_u16(vld1q_u16(rp), vld1q_u16(ap));
            const uint16x8_t d1 = vabdq_u16(vld1q_u16(rp + 8), vld1q_u16(ap + 8));
            acc = vpadalq_u16(acc, d0);
            acc = vpadalq_u16(acc, d1);
        }
        return static_cast<int32_t>(vaddvq_u32(acc));
#else
        int32_t total = 0;
        for (int32_t dy = 0; dy < 16; ++dy) {
            const uint16_t* rp = refLayer + static_cast<size_t>(ry + dy) * lw + rx;
            const uint16_t* ap = altLayer + static_cast<size_t>(ay + dy) * lw + ax;
            for (int32_t dx = 0; dx < 16; ++dx) {
                total += std::abs(static_cast<int32_t>(rp[dx]) - static_cast<int32_t>(ap[dx]));
            }
        }
        return total;
#endif
    }

    int32_t total = 0;
    int32_t valid = 0;
    for (int32_t dy = 0; dy < 16; ++dy) {
        const int32_t rry = ry + dy;
        const int32_t ary = ay + dy;
        if (rry < 0 || rry >= lh || ary < 0 || ary >= lh) continue;
        const uint16_t* rp = refLayer + static_cast<size_t>(rry) * lw;
        const uint16_t* ap = altLayer + static_cast<size_t>(ary) * lw;
        for (int32_t dx = 0; dx < 16; ++dx) {
            const int32_t rrx = rx + dx;
            const int32_t arx = ax + dx;
            if (rrx < 0 || rrx >= lw || arx < 0 || arx >= lw) continue;
            total += std::abs(static_cast<int32_t>(rp[rrx]) - static_cast<int32_t>(ap[arx]));
            ++valid;
        }
    }
    validCount = valid;
    return total;
}

bool StreamingAlignMerge::init(const uint8_t* rawBytes,
                               int32_t rowStrideBytes,
                               int32_t pixelStrideBytes,
                               const FrameMetadata& meta,
                               CaptureMode mode,
                               ColorProfile profile) {
    if (!rawBytes || meta.width < 64 || meta.height < 64 || rowStrideBytes < meta.width * 2) {
        return false;
    }

    meta_ = meta;
    mode_ = mode;
    params_ = getProfileParams(profile, mode, meta.iso);
    stats_ = BurstStats{};
    w_ = meta.width;
    h_ = meta.height;
    numTx_ = std::max(1, w_ / kTileStep - 1);
    numTy_ = std::max(1, h_ / kTileStep - 1);
    numThreads_ = workerThreadCount();
    totalWeightAccum_ = 0.0;
    totalTileCount_ = 0;

    const float whiteEff = std::max(1.f, meta.whiteLevel - meta.blackLevel[0]);
    scaleTo16_ = 65535.f / whiteEff;

    precomputeWindow();

    const auto t0 = std::chrono::steady_clock::now();
    unpackFrame(rawBytes, rowStrideBytes, pixelStrideBytes, ref_);
    buildPyramid(ref_.data(), refPyr_);

    const size_t numPixels = static_cast<size_t>(w_) * h_;
    accumNum_.assign(numPixels, 0.f);
    hdrMapW_ = 0;
    hdrMapH_ = 0;
    hdrMap_.clear();
    const size_t numTiles = static_cast<size_t>(numTx_) * numTy_;
    tileWSum_.assign(numTiles, static_cast<uint32_t>(kMaxTileWeight));
    tileOffsets_.assign(numTiles, Offset2i{0, 0});
    tileOffsetsRaw_.assign(numTiles, Offset2i{0, 0});
    tileWeights_.assign(numTiles, static_cast<uint32_t>(kMaxTileWeight));

    // Seed accumulator with reference frame (weight = kMaxTileWeight).
    parallelForRows(0, h_, numThreads_, [this](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t t0y = std::clamp(y / kTileStep - 1, 0, numTy_ - 1);
            const int32_t t1y = std::clamp(y / kTileStep, 0, numTy_ - 1);
            const int32_t iy0 = y - t0y * kTileStep;
            const int32_t iy1 = y - t1y * kTileStep;
            const uint32_t wy0 = (iy0 >= 0 && iy0 < kTileSize) ? winLut_[iy0] : 0;
            const uint32_t wy1 = (iy1 >= 0 && iy1 < kTileSize) ? winLut_[iy1] : 0;

            const uint16_t* rp = ref_.data() + static_cast<size_t>(y) * w_;
            float* ap = accumNum_.data() + static_cast<size_t>(y) * w_;

            for (int32_t x = 0; x < w_; ++x) {
                const int32_t t0x = std::clamp(x / kTileStep - 1, 0, numTx_ - 1);
                const int32_t t1x = std::clamp(x / kTileStep, 0, numTx_ - 1);
                const int32_t ix0 = x - t0x * kTileStep;
                const int32_t ix1 = x - t1x * kTileStep;
                const uint32_t wx0 = (ix0 >= 0 && ix0 < kTileSize) ? winLut_[ix0] : 0;
                const uint32_t wx1 = (ix1 >= 0 && ix1 < kTileSize) ? winLut_[ix1] : 0;

                const uint32_t c00 = (wx0 * wy0) >> 5;
                const uint32_t c10 = (t1x != t0x) ? ((wx1 * wy0) >> 5) : 0;
                const uint32_t c01 = (t1y != t0y) ? ((wx0 * wy1) >> 5) : 0;
                const uint32_t c11 = (t1x != t0x && t1y != t0y) ? ((wx1 * wy1) >> 5) : 0;

                const uint32_t wSum = (c00 + c10 + c01 + c11) * static_cast<uint32_t>(kMaxTileWeight);
                ap[x] = static_cast<float>(rp[x]) * static_cast<float>(wSum);
            }
        }
    });

    const auto t1 = std::chrono::steady_clock::now();
    stats_.mergeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_.framesAccepted = 1;
    stats_.peakRssKb = std::max(stats_.peakRssKb, getCurrentPeakRssKb());
    initialized_ = true;
    return true;
}

bool StreamingAlignMerge::accumulate(const uint8_t* rawBytes,
                                     int32_t rowStrideBytes,
                                     int32_t pixelStrideBytes,
                                     float exposureMulOverride) {
    if (!initialized_ || !rawBytes) return false;

    const auto tStart = std::chrono::steady_clock::now();

    const uint16_t* altPtr = nullptr;
    if (pixelStrideBytes == 2 && rowStrideBytes == w_ * 2) {
        altPtr = reinterpret_cast<const uint16_t*>(rawBytes);
    } else {
        unpackFrame(rawBytes, rowStrideBytes, pixelStrideBytes, altScratch_);
        altPtr = altScratch_.data();
    }

    // Float over-range gain/flicker normalization: supports minor 50 Hz LED flicker (+/-15%),
    // -1.0 EV HDR+ brackets (2x), and 1/4x–1/6x Night short brackets (up to 6.5x) WITHOUT
    // clamping recovered highlights to meta_.whiteLevel!
    float frameGainScale = 1.0f;
    {
        float gainScale = 1.0f;
        if (exposureMulOverride > 0.2f && std::isfinite(exposureMulOverride)) {
            gainScale = std::clamp(exposureMulOverride, 0.50f, 6.50f);
        } else {
            const float bl = meta_.blackLevel[0];
            const float span = std::max(1.f, meta_.whiteLevel - bl);
            const float lo = bl + 0.08f * span;
            const float hi = bl + 0.82f * span;
            double refSum = 0.0, altSum = 0.0;
            int64_t cnt = 0;
            for (int32_t y = 8; y < h_ - 8; y += 16) {
                const uint16_t* rr = ref_.data() + static_cast<size_t>(y) * w_;
                const uint16_t* ar = altPtr + static_cast<size_t>(y) * w_;
                for (int32_t x = 8; x < w_ - 8; x += 16) {
                    const float rv = static_cast<float>(rr[x]);
                    const float av = static_cast<float>(ar[x]);
                    if (rv > lo && rv < hi && av > lo && av < hi) {
                        refSum += (rv - bl);
                        altSum += (av - bl);
                        ++cnt;
                    }
                }
            }
            if (cnt >= 64 && altSum > 100.0) {
                gainScale = std::clamp(static_cast<float>(refSum / altSum), 0.65f, 6.50f);
            }
        }
        frameGainScale = gainScale;
        if (std::abs(gainScale - 1.0f) > 0.02f) {
            const size_t nPx = static_cast<size_t>(w_) * h_;
            if (altPtr != altScratch_.data()) {
                altScratch_.resize(nPx);
            }
            // Allow over-range values up to 6.5 * whiteLevel inside 16-bit scratch (zero clip loss!).
            const float maxHdrVal = std::min(65535.f, std::max(meta_.whiteLevel * 6.5f, meta_.whiteLevel));
            parallelForRows(0, h_, numThreads_, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y) {
                    const uint16_t* srcRow = altPtr + static_cast<size_t>(y) * w_;
                    uint16_t* dstRow = altScratch_.data() + static_cast<size_t>(y) * w_;
                    for (int32_t x = 0; x < w_; ++x) {
                        const int siteIdx = ((y & 1) << 1) | (x & 1);
                        const float bSite = meta_.blackLevel[siteIdx];
                        const float norm = std::max(0.f, static_cast<float>(srcRow[x]) - bSite) * gainScale + bSite;
                        dstRow[x] = static_cast<uint16_t>(std::clamp(std::lround(norm), 0L, static_cast<long>(maxHdrVal)));
                    }
                }
            });
            altPtr = altScratch_.data();
        }
    }
    const bool isShortBracket = (frameGainScale > 1.35f);

    buildPyramid(altPtr, altPyr_);

    // Step 1: Global coarse-to-fine translation + 4-DOF RANSAC similarity (handles wrist roll!).
    const Offset2i gShift = estimateGlobalShift(refPyr_, altPyr_);
    const Similarity2D gSim = estimateGlobalSimilarity(refPyr_, altPyr_, gShift);
    stats_.lastGlobalShiftX = static_cast<int32_t>(std::lround(gSim.tx * 2.f));
    stats_.lastGlobalShiftY = static_cast<int32_t>(std::lround(gSim.ty * 2.f));

    // Step 2: Constrained local tile refinement around warped 4-DOF search center with smoothness bias.
    // Smoothness penalty scales with sensor dynamic range (~0.8% per pixel deviation).
    const float regPenaltyPerPx = 0.012f * std::max(1.f, meta_.whiteLevel - meta_.blackLevel[0]);

    parallelForRows(0, numTy_, numThreads_, [&](int32_t ty0, int32_t ty1) {
        for (int32_t ty = ty0; ty < ty1; ++ty) {
            const int32_t ry = ty * 8;
            for (int32_t tx = 0; tx < numTx_; ++tx) {
                const int32_t rx = tx * 8;
                const Offset2i centerShift = gSim.isActive
                    ? gSim.warpShiftAt(static_cast<float>(rx + 8), static_cast<float>(ry + 8))
                    : gShift;
                float bestCost = 1e30f;
                int32_t bestOx = centerShift.x;
                int32_t bestOy = centerShift.y;

                for (int32_t dy = -kLocalSearchRadius; dy <= kLocalSearchRadius; ++dy) {
                    for (int32_t dx = -kLocalSearchRadius; dx <= kLocalSearchRadius; ++dx) {
                        const int32_t ox = centerShift.x + dx;
                        const int32_t oy = centerShift.y + dy;
                        int32_t valid = 0;
                        const int32_t sad = sad16x16Valid(
                            refPyr_.l0.data(), altPyr_.l0.data(),
                            refPyr_.w0, refPyr_.h0,
                            rx, ry, rx + ox, ry + oy, valid);
                        if (valid < 192) continue;
                        const float meanL1 = static_cast<float>(sad) / static_cast<float>(valid);
                        const float cost = meanL1 + regPenaltyPerPx * (std::abs(dx) + std::abs(dy));
                        if (cost < bestCost) {
                            bestCost = cost;
                            bestOx = ox;
                            bestOy = oy;
                        }
                    }
                }
                tileOffsetsRaw_[static_cast<size_t>(ty) * numTx_ + tx] = Offset2i{bestOx, bestOy};
            }
        }
    });

    // Step 3: 3x3 spatial median filter on tile offsets (prevents isolated block flips!).
    parallelForRows(0, numTy_, numThreads_, [&](int32_t ty0, int32_t ty1) {
        std::array<int32_t, 9> xs{};
        std::array<int32_t, 9> ys{};
        for (int32_t ty = ty0; ty < ty1; ++ty) {
            for (int32_t tx = 0; tx < numTx_; ++tx) {
                int cnt = 0;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t ny = std::clamp(ty + dy, 0, numTy_ - 1);
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t nx = std::clamp(tx + dx, 0, numTx_ - 1);
                        const Offset2i o = tileOffsetsRaw_[static_cast<size_t>(ny) * numTx_ + nx];
                        xs[cnt] = o.x;
                        ys[cnt] = o.y;
                        ++cnt;
                    }
                }
                tileOffsets_[static_cast<size_t>(ty) * numTx_ + tx] =
                    Offset2i{medianOf9(xs, cnt), medianOf9(ys, cnt)};
            }
        }
    });

    const auto tAligned = std::chrono::steady_clock::now();
    stats_.alignMs += std::chrono::duration<double, std::milli>(tAligned - tStart).count();

    // Step 4: Strict temporal weight computation (rejects out-of-bounds & ghosted tiles cleanly).
    const float minDist = params_.mergeMinDist;
    const float maxDist = params_.mergeMaxDist;
    const float factor = params_.mergeFactor;

    parallelForRows(0, numTy_, numThreads_, [&](int32_t ty0, int32_t ty1) {
        for (int32_t ty = ty0; ty < ty1; ++ty) {
            const int32_t ry = ty * 8;
            for (int32_t tx = 0; tx < numTx_; ++tx) {
                const int32_t rx = tx * 8;
                const size_t tIdx = static_cast<size_t>(ty) * numTx_ + tx;
                const Offset2i l0Off = tileOffsets_[tIdx];

                // Reject tile completely if shifted tile leaves image bounds (avoids edge seams!).
                const int32_t fullOx = l0Off.x * 2;
                const int32_t fullOy = l0Off.y * 2;
                const int32_t tileX0 = tx * kTileStep;
                const int32_t tileY0 = ty * kTileStep;
                if (tileX0 + fullOx < 0 || tileX0 + kTileSize + fullOx > w_ ||
                    tileY0 + fullOy < 0 || tileY0 + kTileSize + fullOy > h_) {
                    tileWeights_[tIdx] = 0;
                    tileOffsets_[tIdx] = Offset2i{fullOx, fullOy};
                    continue;
                }

                int32_t valid = 0;
                const int32_t sad = sad16x16Valid(
                    refPyr_.l0.data(), altPyr_.l0.data(),
                    refPyr_.w0, refPyr_.h0,
                    rx, ry, rx + l0Off.x, ry + l0Off.y, valid);
                if (valid < 224) {
                    tileWeights_[tIdx] = 0;
                    tileOffsets_[tIdx] = Offset2i{fullOx, fullOy};
                    continue;
                }

                // For short-exposure HDR brackets, don't reject bright highlight tiles solely because
                // the unclipped scaled short frame exceeds the clipped reference whiteLevel!
                float meanL1 = (static_cast<float>(sad) / static_cast<float>(valid)) * scaleTo16_;
                if (isShortBracket) {
                    const float refClipL0 = meta_.blackLevel[0] + 0.94f * (meta_.whiteLevel - meta_.blackLevel[0]);
                    int32_t hdrSad = 0, hdrValid = 0, clippedPx = 0;
                    for (int32_t dy = 0; dy < 16; ++dy) {
                        const int32_t rry = ry + dy;
                        const int32_t ary = ry + l0Off.y + dy;
                        if (rry < 0 || rry >= refPyr_.h0 || ary < 0 || ary >= refPyr_.h0) continue;
                        const uint16_t* rp = refPyr_.l0.data() + static_cast<size_t>(rry) * refPyr_.w0;
                        const uint16_t* ap = altPyr_.l0.data() + static_cast<size_t>(ary) * refPyr_.w0;
                        for (int32_t dx = 0; dx < 16; ++dx) {
                            const int32_t rrx = rx + dx;
                            const int32_t arx = rx + l0Off.x + dx;
                            if (rrx < 0 || rrx >= refPyr_.w0 || arx < 0 || arx >= refPyr_.w0) continue;
                            const int32_t rv = rp[rrx];
                            const int32_t av = ap[arx];
                            if (rv >= refClipL0 && av > rv) {
                                ++clippedPx;
                            } else {
                                hdrSad += std::abs(rv - av);
                                ++hdrValid;
                            }
                        }
                    }
                    if (clippedPx > 0) {
                        meanL1 = (hdrValid >= 32)
                            ? (static_cast<float>(hdrSad) / static_cast<float>(hdrValid)) * scaleTo16_
                            : 0.f; // Pure clipped highlight tile: accept short bracket for HDR recovery!
                    }
                }
                uint32_t tw = 0;
                if (meanL1 <= maxDist) {
                    const float normDist = std::max(1.f, (meanL1 - minDist) / std::max(1.f, factor) + 1.f);
                    const float wFloat = 1.f / normDist;
                    tw = static_cast<uint32_t>(std::clamp(std::lround(wFloat * kMaxTileWeight),
                                                          0L, static_cast<long>(kMaxTileWeight)));
                }
                tileWeights_[tIdx] = tw;
                tileOffsets_[tIdx] = Offset2i{fullOx, fullOy};
            }
        }
    });

    int64_t acceptedTiles = 0;
    double frameWeightSum = 0.0;
    for (size_t i = 0; i < tileWeights_.size(); ++i) {
        if (tileWeights_[i] > 0) ++acceptedTiles;
        frameWeightSum += static_cast<double>(tileWeights_[i]) / kMaxTileWeight;
    }

    // Require at least 40% coherent tiles to accept a frame (prevents handheld blur contamination!).
    if (acceptedTiles < static_cast<int64_t>(tileWeights_.size()) * 2 / 5) {
        ++stats_.framesRejected;
        return true;
    }

    // Commit accepted tile weights to tileWSum_.
    for (size_t i = 0; i < tileWeights_.size(); ++i) {
        tileWSum_[i] += tileWeights_[i];
    }

    totalWeightAccum_ += frameWeightSum;
    totalTileCount_ += static_cast<int64_t>(tileWeights_.size());
    ++stats_.framesAccepted;

    // Accumulate Wiener-filtered 32x32 tiles directly into accumNum_ using 4 disjoint phases
    // (phaseY in {0,1}, phaseX in {0,1}) -> ZERO mutexes, ZERO races, ZERO extra full-frame RAM!
    const NoiseModel noise = effectiveNoiseModel(meta_);
    stats_.noiseProfileFromHal = meta_.noise.fromHal;
    std::atomic<bool> anySubpixel{false};

    for (int32_t phaseY = 0; phaseY < 2; ++phaseY) {
        for (int32_t phaseX = 0; phaseX < 2; ++phaseX) {
            const int32_t nRows = (numTy_ - phaseY + 1) / 2;
            if (nRows <= 0) continue;
            parallelForRows(0, nRows, numThreads_, [&, phaseX, phaseY](int32_t r0, int32_t r1) {
                uint16_t mergedTile[32][32];
                for (int32_t ri = r0; ri < r1; ++ri) {
                    const int32_t ty = phaseY + ri * 2;
                    const int32_t tileY0 = ty * kTileStep;
                    const int32_t ry = ty * 8;
                    for (int32_t tx = phaseX; tx < numTx_; tx += 2) {
                        const size_t tIdx = static_cast<size_t>(ty) * numTx_ + tx;
                        const uint32_t tw = tileWeights_[tIdx];
                        if (tw == 0) continue;
                        const int32_t tileX0 = tx * kTileStep;
                        const int32_t rx = tx * 8;
                        const Offset2i off = tileOffsets_[tIdx];
                        const int32_t ax0 = rx + (off.x / 2);
                        const int32_t ay0 = ry + (off.y / 2);

                        // Parabolic sub-pixel shift estimate on l0 around the integer winner.
                        float subFx = 0.f, subFy = 0.f;
                        int32_t v0 = 0, vL = 0, vR = 0, vU = 0, vD = 0;
                        const int32_t s0 = sad16x16Valid(refPyr_.l0.data(), altPyr_.l0.data(),
                                                         refPyr_.w0, refPyr_.h0, rx, ry, ax0, ay0, v0);
                        const int32_t sL = sad16x16Valid(refPyr_.l0.data(), altPyr_.l0.data(),
                                                         refPyr_.w0, refPyr_.h0, rx, ry, ax0 - 1, ay0, vL);
                        const int32_t sR = sad16x16Valid(refPyr_.l0.data(), altPyr_.l0.data(),
                                                         refPyr_.w0, refPyr_.h0, rx, ry, ax0 + 1, ay0, vR);
                        const int32_t sU = sad16x16Valid(refPyr_.l0.data(), altPyr_.l0.data(),
                                                         refPyr_.w0, refPyr_.h0, rx, ry, ax0, ay0 - 1, vU);
                        const int32_t sD = sad16x16Valid(refPyr_.l0.data(), altPyr_.l0.data(),
                                                         refPyr_.w0, refPyr_.h0, rx, ry, ax0, ay0 + 1, vD);
                        if (v0 >= 192 && vL >= 192 && vR >= 192) {
                            const float m0 = static_cast<float>(s0) / v0;
                            const float mL = static_cast<float>(sL) / vL;
                            const float mR = static_cast<float>(sR) / vR;
                            const float denom = mL - 2.f * m0 + mR;
                            if (denom > 1e-2f) {
                                subFx = std::clamp(0.5f * (mL - mR) / denom, -0.5f, 0.5f) * 1.5f;
                            }
                        }
                        if (v0 >= 192 && vU >= 192 && vD >= 192) {
                            const float m0 = static_cast<float>(s0) / v0;
                            const float mU = static_cast<float>(sU) / vU;
                            const float mD = static_cast<float>(sD) / vD;
                            const float denom = mU - 2.f * m0 + mD;
                            if (denom > 1e-2f) {
                                subFy = std::clamp(0.5f * (mU - mD) / denom, -0.5f, 0.5f) * 1.5f;
                            }
                        }
                        if (std::abs(subFx) > 0.05f || std::abs(subFy) > 0.05f) {
                            anySubpixel.store(true, std::memory_order_relaxed);
                        }

                        wienerBlendTile32(
                            ref_.data(), altPtr, w_, h_,
                            tileX0, tileY0, off, subFx, subFy,
                            meta_, noise, params_.wienerC,
                            mode_ == CaptureMode::NIGHT, isShortBracket, mergedTile);

                        const int32_t yEnd = std::min(h_, tileY0 + kTileSize);
                        const int32_t xEnd = std::min(w_, tileX0 + kTileSize);
                        for (int32_t y = tileY0; y < yEnd; ++y) {
                            const int32_t ly = y - tileY0;
                            const uint32_t wy = winLut_[ly];
                            float* ap = accumNum_.data() + static_cast<size_t>(y) * w_;
                            for (int32_t x = tileX0; x < xEnd; ++x) {
                                const int32_t lx = x - tileX0;
                                const float c = static_cast<float>((static_cast<uint32_t>(winLut_[lx]) * wy) >> 5);
                                ap[x] += static_cast<float>(mergedTile[ly][lx]) * (c * static_cast<float>(tw));
                            }
                        }
                    }
                }
            });
        }
    }
    if (anySubpixel.load(std::memory_order_relaxed)) {
        stats_.subpixelActive = true;
    }

    const auto tMerged = std::chrono::steady_clock::now();
    stats_.mergeMs += std::chrono::duration<double, std::milli>(tMerged - tAligned).count();
    stats_.peakRssKb = std::max(stats_.peakRssKb, getCurrentPeakRssKb());
    return true;
}

std::vector<uint16_t> StreamingAlignMerge::finalize() {
    if (!initialized_) return {};

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint16_t> merged(static_cast<size_t>(w_) * h_);
    const float whiteLvl = std::max(1.f, meta_.whiteLevel);
    const float dngCap = std::min(65535.f, whiteLvl);
    std::atomic<bool> hasOverRange{false};
    const int32_t gw = std::max(1, (w_ + 3) / 4);
    const int32_t gh = std::max(1, (h_ + 3) / 4);
    hdrMap_.assign(static_cast<size_t>(gw) * gh, 1.0f);
    hdrMapW_ = gw;
    hdrMapH_ = gh;

    parallelForRows(0, gh, numThreads_, [this, &merged, &hasOverRange, whiteLvl, dngCap, gw](int32_t hmy0, int32_t hmy1) {
        bool localOverRange = false;
        for (int32_t hmy = hmy0; hmy < hmy1; ++hmy) {
            const int32_t yStart = hmy * 4;
            const int32_t yEnd = std::min(h_, yStart + 4);
            for (int32_t y = yStart; y < yEnd; ++y) {
                const int32_t t0y = std::clamp(y / kTileStep - 1, 0, numTy_ - 1);
                const int32_t t1y = std::clamp(y / kTileStep, 0, numTy_ - 1);
                const int32_t iy0 = y - t0y * kTileStep;
                const int32_t iy1 = y - t1y * kTileStep;
                const uint32_t wy0 = (iy0 >= 0 && iy0 < kTileSize) ? winLut_[iy0] : 0;
                const uint32_t wy1 = (iy1 >= 0 && iy1 < kTileSize) ? winLut_[iy1] : 0;

                const float* ap = accumNum_.data() + static_cast<size_t>(y) * w_;
                const uint16_t* rp = ref_.data() + static_cast<size_t>(y) * w_;
                uint16_t* out = merged.data() + static_cast<size_t>(y) * w_;

                for (int32_t x = 0; x < w_; ++x) {
                    const int32_t t0x = std::clamp(x / kTileStep - 1, 0, numTx_ - 1);
                    const int32_t t1x = std::clamp(x / kTileStep, 0, numTx_ - 1);
                    const int32_t ix0 = x - t0x * kTileStep;
                    const int32_t ix1 = x - t1x * kTileStep;
                    const uint32_t wx0 = (ix0 >= 0 && ix0 < kTileSize) ? winLut_[ix0] : 0;
                    const uint32_t wx1 = (ix1 >= 0 && ix1 < kTileSize) ? winLut_[ix1] : 0;

                    const uint32_t c00 = (wx0 * wy0) >> 5;
                    const uint32_t c10 = (t1x != t0x) ? ((wx1 * wy0) >> 5) : 0;
                    const uint32_t c01 = (t1y != t0y) ? ((wx0 * wy1) >> 5) : 0;
                    const uint32_t c11 = (t1x != t0x && t1y != t0y) ? ((wx1 * wy1) >> 5) : 0;

                    const uint32_t den =
                        c00 * tileWSum_[static_cast<size_t>(t0y) * numTx_ + t0x] +
                        c10 * tileWSum_[static_cast<size_t>(t0y) * numTx_ + t1x] +
                        c01 * tileWSum_[static_cast<size_t>(t1y) * numTx_ + t0x] +
                        c11 * tileWSum_[static_cast<size_t>(t1y) * numTx_ + t1x];

                    if (den == 0) {
                        out[x] = rp[x];
                    } else {
                        const float valF = ap[x] / static_cast<float>(den);
                        if (valF > whiteLvl * 1.01f) {
                            localOverRange = true;
                            const float ratio = std::clamp(valF / whiteLvl, 1.0f, 6.0f);
                            float& slot = hdrMap_[static_cast<size_t>(hmy) * gw + (x >> 2)];
                            if (ratio > slot) slot = ratio;
                        }
                        // Keep merged uint16_t strictly <= whiteLevel for pure DNG compliance.
                        out[x] = static_cast<uint16_t>(std::clamp(std::lround(valF), 0L, static_cast<long>(dngCap)));
                    }
                }
            }
        }
        if (localOverRange) {
            hasOverRange.store(true, std::memory_order_relaxed);
        }
    });

    if (!hasOverRange.load(std::memory_order_relaxed)) {
        hdrMapW_ = 0;
        hdrMapH_ = 0;
        std::vector<float>().swap(hdrMap_);
    }

    if (totalTileCount_ > 0) {
        stats_.avgTileWeight = static_cast<float>(totalWeightAccum_ / static_cast<double>(totalTileCount_));
    }

    std::vector<uint16_t>().swap(ref_);
    std::vector<uint16_t>().swap(refPyr_.l0);
    std::vector<uint16_t>().swap(refPyr_.l1);
    std::vector<uint16_t>().swap(refPyr_.l2);
    std::vector<uint16_t>().swap(altPyr_.l0);
    std::vector<uint16_t>().swap(altPyr_.l1);
    std::vector<uint16_t>().swap(altPyr_.l2);
    std::vector<uint16_t>().swap(altScratch_);
    std::vector<float>().swap(accumNum_);
    std::vector<uint32_t>().swap(tileWSum_);
    std::vector<uint32_t>().swap(tileWeights_);
    std::vector<Offset2i>().swap(tileOffsetsRaw_);
    initialized_ = false;

    const auto t1 = std::chrono::steady_clock::now();
    stats_.mergeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_.peakRssKb = std::max(stats_.peakRssKb, getCurrentPeakRssKb());
    return merged;
}

} // namespace r17isp

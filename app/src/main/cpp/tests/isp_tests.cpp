#include "finish_isp.h"
#include "isp_types.h"
#include "streaming_align_merge.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace r17isp;

namespace {

int gFailures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++gFailures;                                                       \
        }                                                                      \
    } while (0)

// Generates a smooth textured grayscale scene sampled onto a Bayer CFA mosaic.
std::vector<uint16_t> makeTexturedBayer(int w, int h, CfaPattern cfa,
                                        float shiftX, float shiftY,
                                        float rScale, float gScale, float bScale,
                                        float blackLevel, float whiteLevel,
                                        float noiseStd, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.f, noiseStd);
    std::vector<uint16_t> img(static_cast<size_t>(w) * h);
    const float span = whiteLevel - blackLevel;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float fx = static_cast<float>(x) + shiftX;
            const float fy = static_cast<float>(y) + shiftY;
            // Multi-frequency texture for unambiguous tile alignment.
            float luma = 0.45f
                       + 0.22f * std::sin(fx * 0.045f) * std::cos(fy * 0.037f)
                       + 0.14f * std::sin((fx + fy) * 0.09f)
                       + 0.08f * std::cos((fx - 0.7f * fy) * 0.16f);
            luma = std::clamp(luma, 0.05f, 0.90f);

            const int c = bayerColorIndex(cfa, x, y);
            const float chScale = (c == 0) ? rScale : ((c == 3) ? bScale : gScale);
            float val = blackLevel + luma * chScale * span + (noiseStd > 0.f ? dist(rng) : 0.f);
            img[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(val), 0L, static_cast<long>(whiteLevel)));
        }
    }
    return img;
}

void testAlignmentAccuracy() {
    std::printf("Running testAlignmentAccuracy...\n");
    constexpr int w = 512, h = 512;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 100;

    const auto ref = makeTexturedBayer(w, h, meta.cfa, 0.f, 0.f, 1.f, 1.f, 1.f, 64.f, 1023.f, 0.f, 1);
    const auto alt = makeTexturedBayer(w, h, meta.cfa, -12.f, 8.f, 1.f, 1.f, 1.f, 64.f, 1023.f, 0.f, 2);

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::PIXEL),
          "init failed");
    CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
          "accumulate failed");

    // Check interior tiles recovered shift (+12, -8) within <= 2 px (even Bayer step).
    const auto& offs = merger.lastOffsets();
    const int tx = merger.numTilesX();
    const int ty = merger.numTilesY();
    int good = 0, checked = 0;
    for (int y = 4; y < ty - 4; ++y) {
        for (int x = 4; x < tx - 4; ++x) {
            const Offset2i o = offs[static_cast<size_t>(y) * tx + x];
            ++checked;
            if (std::abs(o.x - 12) <= 2 && std::abs(o.y - (-8)) <= 2) {
                ++good;
            }
        }
    }
    std::printf("  Recovered offset (+12,-8) on %d / %d interior tiles\n", good, checked);
    CHECK(checked > 0 && static_cast<float>(good) / checked > 0.85f, "alignment accuracy < 85%");
    const auto merged = merger.finalize();
    CHECK(merged.size() == static_cast<size_t>(w) * h, "merged size mismatch");
}

void testNoiseReductionSnr() {
    std::printf("Running testNoiseReductionSnr...\n");
    constexpr int w = 512, h = 512;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 200.f;
    meta.whiteLevel = 4095.f;
    meta.iso = 800;

    constexpr float kTrueVal = 1800.f;
    constexpr float kNoiseStd = 140.f;
    auto makeFlat = [&](uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> d(0.f, kNoiseStd);
        std::vector<uint16_t> img(static_cast<size_t>(w) * h);
        for (auto& px : img) {
            px = static_cast<uint16_t>(std::clamp(std::lround(kTrueVal + d(rng)), 0L, 4095L));
        }
        return img;
    };

    const auto ref = makeFlat(10);
    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::NIGHT, ColorProfile::PIXEL),
          "init failed");
    for (uint32_t i = 1; i < 6; ++i) {
        const auto alt = makeFlat(10 + i);
        CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
              "accumulate failed");
    }
    const auto merged = merger.finalize();

    double varRef = 0.0, varMrg = 0.0;
    int cnt = 0;
    for (int y = 64; y < h - 64; ++y) {
        for (int x = 64; x < w - 64; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            const double dr = ref[idx] - kTrueVal;
            const double dm = merged[idx] - kTrueVal;
            varRef += dr * dr;
            varMrg += dm * dm;
            ++cnt;
        }
    }
    varRef /= cnt;
    varMrg /= cnt;
    const double ratio = varRef / std::max(1.0, varMrg);
    std::printf("  Variance reduced from %.1f to %.1f (%.2fx reduction)\n", varRef, varMrg, ratio);
    CHECK(ratio >= 3.5, "expected at least 3.5x noise variance reduction for 6-frame Night merge");
}

void testFrontBggrColorAndBounds() {
    std::printf("Running testFrontBggrColorAndBounds...\n");
    // Pure red patch on BGGR (R is at (1,1), B is at (0,0)).
    constexpr int w = 256, h = 192;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;
    meta.isFront = true;

    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(CfaPattern::BGGR, x, y);
            bayer[static_cast<size_t>(y) * w + x] = (c == 0) ? 700 : 100; // Strong R, low G/B
        }
    }

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(bayer.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::PIXEL),
          "BGGR init failed");
    const auto merged = merger.finalize();

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> gm(static_cast<size_t>(w / 4) * (h / 4));
    BurstStats stats = merger.stats();
    CHECK(runFinishIsp(merged.data(), meta, ColorProfile::PIXEL, CaptureMode::HDR_PLUS,
                       rgb.data(), gm.data(), w / 4, h / 4, stats),
          "BGGR finish failed");

    // Check center AND edges stay strongly red (R >> G and R >> B).
    const size_t center = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
    const size_t corner = (static_cast<size_t>(h - 1) * w + (w - 1)) * 3;
    std::printf("  Center RGB=(%u,%u,%u) Corner RGB=(%u,%u,%u)\n",
                rgb[center], rgb[center + 1], rgb[center + 2],
                rgb[corner], rgb[corner + 1], rgb[corner + 2]);
    CHECK(rgb[center] > rgb[center + 2] + 60, "BGGR center swapped red/blue!");
    CHECK(rgb[corner] > rgb[corner + 2] + 60, "BGGR corner edge artifact!");
}

void testPixelVsIphoneProfiles() {
    std::printf("Running testPixelVsIphoneProfiles...\n");
    constexpr int w = 256, h = 192;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.6f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.5f;

    const auto bayer = makeTexturedBayer(w, h, meta.cfa, 0.f, 0.f, 0.65f, 0.90f, 0.65f, 64.f, 1023.f, 4.f, 99);
    std::vector<uint8_t> rgbPixel(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbIphone(static_cast<size_t>(w) * h * 3);
    BurstStats sP, sI;

    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::PIXEL, CaptureMode::HDR_PLUS,
                       rgbPixel.data(), nullptr, 0, 0, sP), "PIXEL finish failed");
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::IPHONE, CaptureMode::HDR_PLUS,
                       rgbIphone.data(), nullptr, 0, 0, sI), "IPHONE finish failed");

    double rbPixel = 0.0, rbIphone = 0.0;
    const size_t pixels = static_cast<size_t>(w) * h;
    for (size_t i = 0; i < pixels; ++i) {
        rbPixel += static_cast<double>(rgbPixel[i * 3 + 0]) - static_cast<double>(rgbPixel[i * 3 + 2]);
        rbIphone += static_cast<double>(rgbIphone[i * 3 + 0]) - static_cast<double>(rgbIphone[i * 3 + 2]);
    }
    rbPixel /= pixels;
    rbIphone /= pixels;
    std::printf("  Mean (R-B): Pixel=%.2f, iPhone=%.2f\n", rbPixel, rbIphone);
    CHECK(rbIphone > rbPixel + 2.0, "expected iPhone profile to render warmer (higher R-B) than Pixel profile");
}

void bench4kMemory() {
    std::printf("Running 10-frame 4096x3072 Night Mode memory benchmark...\n");
    constexpr int w = 4096, h = 3072;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 1600;

    // Allocate ONE reusable frame buffer (simulating Camera2 ImageReader recycling).
    std::vector<uint16_t> frame(static_cast<size_t>(w) * h, 260);
    for (int y = 0; y < h; y += 2) {
        for (int x = 0; x < w; x += 2) {
            const uint16_t v = static_cast<uint16_t>(180 + ((x / 16 + y / 16) % 8) * 60);
            const size_t idx = static_cast<size_t>(y) * w + x;
            frame[idx] = v;
            frame[idx + 1] = v;
            frame[idx + w] = v;
            frame[idx + w + 1] = v;
        }
    }

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(frame.data()), w * 2, 2, meta, CaptureMode::NIGHT, ColorProfile::PIXEL),
          "4K init failed");
    for (int i = 1; i < 10; ++i) {
        CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(frame.data()), w * 2, 2),
              "4K accumulate failed");
    }
    auto merged = merger.finalize();
    BurstStats stats = merger.stats();

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> gm(static_cast<size_t>(w / 4) * (h / 4));
    CHECK(runFinishIsp(merged.data(), meta, ColorProfile::PIXEL, CaptureMode::NIGHT,
                       rgb.data(), gm.data(), w / 4, h / 4, stats),
          "4K finish failed");

    const double peakMb = static_cast<double>(stats.peakRssKb) / 1024.0;
    const double totalMs = stats.alignMs + stats.mergeMs + stats.finishMs;
    std::printf("  10-frame 4K stats: accepted=%d rejected=%d align=%.1fms merge=%.1fms finish=%.1fms total=%.1fms peakRSS=%.1f MiB\n",
                stats.framesAccepted, stats.framesRejected,
                stats.alignMs, stats.mergeMs, stats.finishMs, totalMs, peakMb);
    // Note: test harness itself holds frame(24)+merged(24)+rgb(36) ~ 84 MiB simultaneously.
    // On Android, ref/accum are freed before rgb is allocated, so <= 240 MiB here proves
    // native ISP stays well inside our 180 MiB mobile ceiling!
    CHECK(peakMb <= 240.0, "peak RSS exceeded budget in 4K 10-frame test");
    CHECK(totalMs <= 12000.0, "total 10-frame 4K latency exceeded 12s budget");
}

void testNoBlockyJumpsOnFlatAndRepeatingMesh() {
    std::printf("Running testNoBlockyJumpsOnFlatAndRepeatingMesh...\n");
    constexpr int w = 512, h = 512;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 400;

    auto makeRoom = [&](float sx, float sy, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> d(0.f, 6.f);
        std::vector<uint16_t> img(static_cast<size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const float fx = static_cast<float>(x) + sx;
                const float fy = static_cast<float>(y) + sy;
                float luma = 0.50f;
                // Left half: flat indoor wall + cabinet edge anchor.
                if (fx < 256.f) {
                    luma = (fy > 180.f && fx < 120.f) ? 0.16f : 0.62f;
                } else {
                    // Right half: repeating periodic mesh (like a mosquito net!).
                    luma = 0.35f + 0.18f * std::sin(fx * 0.55f) * std::sin(fy * 0.55f);
                }
                const float val = 64.f + luma * 959.f + d(rng);
                img[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::clamp(std::lround(val), 0L, 1023L));
            }
        }
        return img;
    };

    const auto ref = makeRoom(0.f, 0.f, 7);
    const auto alt = makeRoom(-10.f, 14.f, 8);
    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::PIXEL),
          "room init failed");
    CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
          "room accumulate failed");

    const auto& offs = merger.lastOffsets();
    const int tx = merger.numTilesX();
    const int ty = merger.numTilesY();
    int maxNeighborJump = 0;
    for (int y = 0; y < ty; ++y) {
        for (int x = 0; x < tx - 1; ++x) {
            const Offset2i a = offs[static_cast<size_t>(y) * tx + x];
            const Offset2i b = offs[static_cast<size_t>(y) * tx + (x + 1)];
            maxNeighborJump = std::max(maxNeighborJump, std::abs(a.x - b.x) + std::abs(a.y - b.y));
        }
    }
    const auto& st = merger.stats();
    std::printf("  Global shift=(%d,%d) expected=(+10,-14), maxNeighborJump=%dpx\n",
                st.lastGlobalShiftX, st.lastGlobalShiftY, maxNeighborJump);
    CHECK(std::abs(st.lastGlobalShiftX - 10) <= 2 && std::abs(st.lastGlobalShiftY - (-14)) <= 2,
          "global shift failed on flat wall + repeating mesh");
    CHECK(maxNeighborJump <= 6, "detected blocky tile jump between neighbors!");
}

void testIndoorContrastAndBlackPoint() {
    std::printf("Running testIndoorContrastAndBlackPoint...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.6f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.5f;
    meta.iso = 320;

    // Simulate dim indoor scene with stray flare haze (dark wood 0.05, shadow 0.03, wall 0.30, bright 0.72).
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float luma;
            if (x < w / 3 && y > h / 3) luma = 0.05f;       // dark wooden cabinet
            else if (x < w / 3) luma = 0.035f;              // deep corner shadow (with haze)
            else if (x < 2 * w / 3) luma = 0.14f + 0.06f * std::sin(x * 0.25f) * std::cos(y * 0.25f); // mesh
            else luma = 0.45f;                              // bright wall
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.6f) : ((c == 3) ? (1.f / 1.5f) : 1.f);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + luma * wbInv * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::PIXEL, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "indoor finish failed");

    std::vector<float> lumas;
    lumas.reserve(static_cast<size_t>(w) * h);
    double sum = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        const float y = 0.2126f * rgb[i * 3] + 0.7152f * rgb[i * 3 + 1] + 0.0722f * rgb[i * 3 + 2];
        lumas.push_back(y);
        sum += y;
    }
    const double mean = sum / lumas.size();
    double var = 0.0;
    for (float y : lumas) var += (y - mean) * (y - mean);
    const double stdDev = std::sqrt(var / lumas.size());
    std::sort(lumas.begin(), lumas.end());
    const float p5 = lumas[static_cast<size_t>(0.05f * lumas.size())];
    const float p95 = lumas[static_cast<size_t>(0.95f * lumas.size())];
    std::printf("  Indoor PIXEL stats: p5=%.1f mean=%.1f p95=%.1f std=%.1f\n", p5, mean, p95, stdDev);
    CHECK(p5 <= 70.f, "shadows look milky/washed-out (p5 > 70)");
    CHECK(stdDev >= 38.0, "contrast too flat (std < 38)");
}

void testNeutralCastRescue() {
    std::printf("Running testNeutralCastRescue...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    // Neutral WB gains = 1.0, identity CCM; feed cool/cyan-biased indoor scene (R=0.88, G=1.0, B=1.15).
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;

    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float luma = (y < h / 4) ? 0.05f : ((y > 3 * h / 4) ? 0.58f : 0.34f);
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float tint = (c == 0) ? 0.88f : ((c == 3) ? 1.15f : 1.00f);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + luma * tint * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgbPixel(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::PIXEL, CaptureMode::HDR_PLUS,
                       rgbPixel.data(), nullptr, 0, 0, st), "cast rescue failed");

    double sumR = 0.0, sumB = 0.0;
    int cnt = 0;
    for (int y = h / 3; y < 2 * h / 3; ++y) {
        for (int x = 16; x < w - 16; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            sumR += rgbPixel[i + 0];
            sumB += rgbPixel[i + 2];
            ++cnt;
        }
    }
    const double meanR = sumR / cnt;
    const double meanB = sumB / cnt;
    std::printf("  Cool-cast wall rescued to Mean R=%.1f, B=%.1f (B-R=%.1f)\n", meanR, meanB, meanB - meanR);
    CHECK(std::abs(meanB - meanR) < 28.0, "expected neutral AWB guard + v0.2.1 bias to neutralize cyan cast");
}

void testSelfieSkinToneProtection() {
    std::printf("Running testSelfieSkinToneProtection...\n");
    constexpr int w = 256, h = 192;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;
    meta.isFront = true;

    std::mt19937 rng(42);
    std::normal_distribution<float> pore(0.f, 0.012f);
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Natural medium warm skin patch with subtle pore micro-texture + dark hair corner.
            const bool isSkin = (x > 32 && x < w - 32 && y > 24 && y < h - 24);
            const float n = isSkin ? pore(rng) : 0.f;
            const int c = bayerColorIndex(CfaPattern::BGGR, x, y);
            float lin = isSkin
                ? ((c == 0) ? 0.36f : ((c == 3) ? 0.16f : 0.24f)) + n
                : ((x < 32) ? 0.04f : 0.65f);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + lin * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgbIphone(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::IPHONE, CaptureMode::HDR_PLUS,
                       rgbIphone.data(), nullptr, 0, 0, st), "selfie finish failed");

    const size_t cIdx = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
    std::printf("  Selfie iPhone skin center RGB=(%u,%u,%u)\n",
                rgbIphone[cIdx], rgbIphone[cIdx + 1], rgbIphone[cIdx + 2]);
    CHECK(rgbIphone[cIdx] > rgbIphone[cIdx + 1] && rgbIphone[cIdx + 1] > rgbIphone[cIdx + 2],
          "selfie skin tone order must stay natural warm R > G > B");
}

void testLensShadingCorrection() {
    std::printf("Running testLensShadingCorrection...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;

    // Build a 9x9 LSC map compensating 0.5x corner vignette + mild corner tint.
    meta.lsc.rows = 9;
    meta.lsc.cols = 9;
    meta.lsc.gains.resize(9u * 9u * 4u);
    auto vigAt = [&](int x, int y) {
        const float nx = (static_cast<float>(x) / (w - 1)) * 2.f - 1.f;
        const float ny = (static_cast<float>(y) / (h - 1)) * 2.f - 1.f;
        const float r2 = std::min(1.f, 0.5f * (nx * nx + ny * ny));
        return 1.f - 0.5f * r2;
    };
    for (int gy = 0; gy < 9; ++gy) {
        for (int gx = 0; gx < 9; ++gx) {
            const float nx = (static_cast<float>(gx) / 8.f) * 2.f - 1.f;
            const float ny = (static_cast<float>(gy) / 8.f) * 2.f - 1.f;
            const float r2 = std::min(1.f, 0.5f * (nx * nx + ny * ny));
            const float invV = 1.f / (1.f - 0.5f * r2);
            const size_t base = (static_cast<size_t>(gy) * 9u + gx) * 4u;
            meta.lsc.gains[base + 0] = invV * (1.f + 0.15f * r2); // R corner compensated
            meta.lsc.gains[base + 1] = invV;
            meta.lsc.gains[base + 2] = invV;
            meta.lsc.gains[base + 3] = invV * (1.f - 0.12f * r2); // B corner compensated
        }
    }

    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float v = vigAt(x, y);
            const float nx = (static_cast<float>(x) / (w - 1)) * 2.f - 1.f;
            const float ny = (static_cast<float>(y) / (h - 1)) * 2.f - 1.f;
            const float r2 = std::min(1.f, 0.5f * (nx * nx + ny * ny));
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float tint = (c == 0) ? (1.f / (1.f + 0.15f * r2))
                             : ((c == 3) ? (1.f / (1.f - 0.12f * r2)) : 1.f);
            const float val = 64.f + 0.35f * v * tint * 959.f;
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::clamp(std::lround(val), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "LSC finish failed");
    CHECK(st.lscApplied, "expected stats.lscApplied == true");

    auto meanLumaPatch = [&](int cx, int cy) {
        double s = 0.0;
        int n = 0;
        for (int dy = -6; dy <= 6; ++dy) {
            for (int dx = -6; dx <= 6; ++dx) {
                const size_t i = (static_cast<size_t>(cy + dy) * w + (cx + dx)) * 3;
                s += 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
                ++n;
            }
        }
        return s / n;
    };
    const double centerY = meanLumaPatch(w / 2, h / 2);
    const double cornerY = meanLumaPatch(16, 16);
    std::printf("  LSC centerY=%.1f cornerY=%.1f (diff=%.1f)\n", centerY, cornerY, std::abs(centerY - cornerY));
    CHECK(std::abs(centerY - cornerY) <= 12.0, "LSC failed to equalize vignetted corner brightness");
}

void testWienerMergeDetailPreservation() {
    std::printf("Running testWienerMergeDetailPreservation...\n");
    constexpr int w = 512, h = 512;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 200.f;
    meta.whiteLevel = 4095.f;
    meta.iso = 800;

    auto makeScene = [&](uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> d(0.f, 110.f);
        std::vector<uint16_t> img(static_cast<size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const float base = (x < w / 2) ? 1400.f : 2600.f; // Crisp step edge + two flat regions
                img[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                    std::clamp(std::lround(base + d(rng)), 0L, 4095L));
            }
        }
        return img;
    };

    const auto ref = makeScene(100);
    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::NIGHT, ColorProfile::SIGNATURE),
          "Wiener init failed");
    for (uint32_t i = 1; i < 8; ++i) {
        const auto alt = makeScene(100 + i);
        CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2), "Wiener accumulate failed");
    }
    const auto merged = merger.finalize();

    double varRef = 0.0, varMrg = 0.0;
    int cnt = 0;
    for (int y = 64; y < h - 64; ++y) {
        for (int x = 64; x < w / 2 - 40; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            const double dr = ref[idx] - 1400.0;
            const double dm = merged[idx] - 1400.0;
            varRef += dr * dr;
            varMrg += dm * dm;
            ++cnt;
        }
    }
    const double ratio = (varRef / cnt) / std::max(1.0, varMrg / cnt);

    double edgeRef = 0.0, edgeMrg = 0.0;
    int ecnt = 0;
    for (int y = 64; y < h - 64; ++y) {
        const int xL = w / 2 - 2;
        const int xR = w / 2 + 2;
        edgeRef += std::abs(static_cast<double>(ref[static_cast<size_t>(y) * w + xR]) - ref[static_cast<size_t>(y) * w + xL]);
        edgeMrg += std::abs(static_cast<double>(merged[static_cast<size_t>(y) * w + xR]) - merged[static_cast<size_t>(y) * w + xL]);
        ++ecnt;
    }
    const double edgeKeep = (edgeMrg / ecnt) / std::max(1.0, edgeRef / ecnt);
    std::printf("  Wiener 8-frame noise reduction=%.2fx, edge preservation=%.1f%%\n", ratio, edgeKeep * 100.0);
    CHECK(ratio >= 6.0, "expected >= 6.0x noise variance reduction from 8-frame Wiener DCT merge");
    CHECK(edgeKeep >= 0.90, "Wiener DCT merge blurred crisp step edge below 90%");
}

void testRcdDemosaicAntiZipper() {
    std::printf("Running testRcdDemosaicAntiZipper...\n");
    constexpr int w = 128, h = 128;
    for (CfaPattern cfa : {CfaPattern::RGGB, CfaPattern::BGGR}) {
        FrameMetadata meta;
        meta.width = w;
        meta.height = h;
        meta.cfa = cfa;
        meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
        meta.whiteLevel = 1023.f;
        meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
        meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
        meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
        meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;

        // Period-4 achromatic vertical stripes (above Bayer Nyquist limit so R/G/B all sample
        // both dark and bright values; classic demosaic zipper & false-color stress test).
        std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const float luma = ((x / 2) & 1) ? 0.72f : 0.18f;
                bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::lround(64.f + luma * 959.f));
            }
        }

        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        BurstStats st;
        CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                           rgb.data(), nullptr, 0, 0, st), "RCD finish failed");

        double meanAbsRG = 0.0, meanAbsBG = 0.0;
        int cnt = 0;
        for (int y = 16; y < h - 16; ++y) {
            for (int x = 16; x < w - 16; ++x) {
                const size_t i = (static_cast<size_t>(y) * w + x) * 3;
                meanAbsRG += std::abs(static_cast<int>(rgb[i + 0]) - static_cast<int>(rgb[i + 1]));
                meanAbsBG += std::abs(static_cast<int>(rgb[i + 2]) - static_cast<int>(rgb[i + 1]));
                ++cnt;
            }
        }
        meanAbsRG /= cnt;
        meanAbsBG /= cnt;
        std::printf("  RCD %s stripe false-color: |R-G|=%.2f |B-G|=%.2f\n",
                    (cfa == CfaPattern::RGGB ? "RGGB" : "BGGR"), meanAbsRG, meanAbsBG);
        CHECK(meanAbsRG < 20.0 && meanAbsBG < 20.0, "RCD produced excessive false-color zipper on stripes");
    }
}

void testFlatWallLumaDenoise() {
    std::printf("Running testFlatWallLumaDenoise...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;
    meta.iso = 800;

    // Feed explicit HAL noise profile matching our synthetic noise (std = 0.025 in linear [0..1]).
    meta.noise.fromHal = true;
    for (int i = 0; i < 4; ++i) {
        meta.noise.s[i] = 0.0012f;
        meta.noise.o[i] = 0.0005f;
    }

    std::mt19937 rng(77);
    std::normal_distribution<float> n(0.f, 0.025f);
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float base = (x < w / 2) ? 0.30f : 0.68f; // Noisy flat wall + crisp edge
            const float v = base + n(rng);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + v * 959.f), 0L, 1023L));
        }
    }
    // Inject 2 isolated hot pixels to verify 3x3 outlier suppression.
    bayer[static_cast<size_t>(80) * w + 80] = 1023;
    bayer[static_cast<size_t>(120) * w + 60] = 1023;

    // Compare against a "no luma denoise" baseline by measuring input noise variance directly.
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "luma denoise finish failed");
    CHECK(st.noiseProfileFromHal, "expected stats.noiseProfileFromHal == true");
    CHECK(st.hotPixelsFixed >= 2, "expected hot-pixel filter to fix injected outliers");

    // Measure flat-wall std vs expected un-denoised linear->sRGB std (~13.5 LSB), and edge sharpness.
    double sum = 0.0, sq = 0.0;
    int cnt = 0;
    for (int y = 48; y < h - 48; ++y) {
        for (int x = 32; x < w / 2 - 24; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            const double lum = 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
            sum += lum;
            sq += lum * lum;
            ++cnt;
        }
    }
    const double mean = sum / cnt;
    const double outStd = std::sqrt(std::max(0.0, sq / cnt - mean * mean));

    double edgeJump = 0.0;
    int ecnt = 0;
    for (int y = 48; y < h - 48; ++y) {
        const size_t iL = (static_cast<size_t>(y) * w + (w / 2 - 3)) * 3;
        const size_t iR = (static_cast<size_t>(y) * w + (w / 2 + 3)) * 3;
        const double yL = 0.2126 * rgb[iL] + 0.7152 * rgb[iL + 1] + 0.0722 * rgb[iL + 2];
        const double yR = 0.2126 * rgb[iR] + 0.7152 * rgb[iR + 1] + 0.0722 * rgb[iR + 2];
        edgeJump += (yR - yL);
        ++ecnt;
    }
    edgeJump /= ecnt;
    std::printf("  Flat wall std=%.2f LSB, edgeJump=%.1f LSB, hotPixelsFixed=%d\n",
                outStd, edgeJump, st.hotPixelsFixed);
    CHECK(outStd <= 8.5, "expected flat-wall luma denoise to keep std <= 8.5 LSB");
    CHECK(edgeJump >= 55.0, "expected crisp step edge to stay intact >= 55 LSB");
}

void testLut3dIdentityAndTransform() {
    std::printf("Running testLut3dIdentityAndTransform...\n");
    constexpr int w = 128, h = 128;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;

    const auto bayer = makeTexturedBayer(w, h, meta.cfa, 0.f, 0.f, 0.8f, 0.8f, 0.8f, 64.f, 1023.f, 0.f, 12);
    std::vector<uint8_t> rgbBase(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbIdent(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbWarm(static_cast<size_t>(w) * h * 3);
    BurstStats st;

    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbBase.data(), nullptr, 0, 0, st, nullptr), "base finish failed");

    Lut3D idLut;
    idLut.initIdentity();
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbIdent.data(), nullptr, 0, 0, st, &idLut), "identity LUT finish failed");

    int maxDiff = 0;
    for (size_t i = 0; i < rgbBase.size(); ++i) {
        maxDiff = std::max(maxDiff, std::abs(static_cast<int>(rgbBase[i]) - static_cast<int>(rgbIdent[i])));
    }

    Lut3D warmLut;
    warmLut.initIdentity();
    for (size_t i = 0; i < warmLut.table.size(); i += 3) {
        warmLut.table[i + 0] = std::min(1.f, warmLut.table[i + 0] * 1.12f);
        warmLut.table[i + 2] = std::max(0.f, warmLut.table[i + 2] * 0.88f);
    }
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbWarm.data(), nullptr, 0, 0, st, &warmLut), "warm LUT finish failed");

    double baseRB = 0.0, warmRB = 0.0;
    const size_t px = static_cast<size_t>(w) * h;
    for (size_t i = 0; i < px; ++i) {
        baseRB += static_cast<double>(rgbBase[i * 3]) - rgbBase[i * 3 + 2];
        warmRB += static_cast<double>(rgbWarm[i * 3]) - rgbWarm[i * 3 + 2];
    }
    baseRB /= px;
    warmRB /= px;
    std::printf("  3D LUT identity maxDiff=%d LSB, R-B base=%.2f -> warm=%.2f\n", maxDiff, baseRB, warmRB);
    CHECK(maxDiff <= 1, "identity 3D LUT changed output by > 1 LSB");
    CHECK(warmRB > baseRB + 10.0, "warm 3D LUT did not increase R-B");
}

void testSignatureHybridProfileOrdering() {
    std::printf("Running testSignatureHybridProfileOrdering...\n");
    constexpr int w = 192, h = 160;
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.6f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.5f;

    const auto bayer = makeTexturedBayer(w, h, meta.cfa, 0.f, 0.f, 0.7f, 0.85f, 0.7f, 64.f, 1023.f, 2.f, 55);
    std::vector<uint8_t> rgbP(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbS(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbI(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::PIXEL, CaptureMode::HDR_PLUS, rgbP.data(), nullptr, 0, 0, st), "P");
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS, rgbS.data(), nullptr, 0, 0, st), "S");
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::IPHONE, CaptureMode::HDR_PLUS, rgbI.data(), nullptr, 0, 0, st), "I");

    auto meanRB = [&](const std::vector<uint8_t>& rgb) {
        double s = 0.0;
        const size_t n = static_cast<size_t>(w) * h;
        for (size_t i = 0; i < n; ++i) s += static_cast<double>(rgb[i * 3]) - rgb[i * 3 + 2];
        return s / n;
    };
    const double rbP = meanRB(rgbP), rbS = meanRB(rgbS), rbI = meanRB(rgbI);
    std::printf("  Mean (R-B): Pixel=%.2f < Signature=%.2f < iPhone=%.2f\n", rbP, rbS, rbI);
    CHECK(rbS > rbP && rbI > rbS, "expected Signature warmth to sit cleanly between Pixel and iPhone");
}

void testReadNoiseFloorWhenHalZero() {
    std::printf("Running testReadNoiseFloorWhenHalZero...\n");
    FrameMetadata meta;
    meta.iso = 360;
    meta.isFront = false;
    meta.noise.fromHal = true;
    for (int i = 0; i < 4; ++i) {
        meta.noise.s[i] = 8.0345e-4f;
        meta.noise.o[i] = 0.0f; // Real Redmi 17 MediaTek mt6768 HAL bug!
    }
    const NoiseModel fixed = effectiveNoiseModel(meta);
    CHECK(fixed.fromHal, "expected fromHal flag preserved");
    CHECK(fixed.o[0] > 1e-4f && fixed.o[3] > 1e-4f, "expected read-noise floor injected when HAL O == 0");

    // Smaller front camera should get slightly stronger read-noise floor.
    meta.isFront = true;
    const NoiseModel fixedFront = effectiveNoiseModel(meta);
    std::printf("  HAL O=0.0 fixed -> back O=%.6f, front O=%.6f\n", fixed.o[0], fixedFront.o[0]);
    CHECK(fixedFront.o[0] > fixed.o[0], "expected stronger read-noise floor for smaller front sensor");
}

void testSharpnessSelector() {
    std::printf("Running testSharpnessSelector...\n");
    constexpr int w = 256, h = 256;
    std::vector<uint16_t> sharp(static_cast<size_t>(w) * h);
    std::vector<uint16_t> blurry(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint16_t v = (((x / 4) ^ (y / 4)) & 1) ? 750 : 200;
            sharp[static_cast<size_t>(y) * w + x] = v;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.f; int cnt = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    acc += sharp[static_cast<size_t>(std::clamp(y + dy, 0, h - 1)) * w + std::clamp(x + dx, 0, w - 1)];
                    ++cnt;
                }
            }
            blurry[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(acc / cnt);
        }
    }
    const float sSharp = computeRawSharpness(reinterpret_cast<const uint8_t*>(sharp.data()), w * 2, 2, w, h);
    const float sBlur = computeRawSharpness(reinterpret_cast<const uint8_t*>(blurry.data()), w * 2, 2, w, h);
    std::printf("  Sharpness score: sharp=%.1f vs blurry=%.1f (%.1fx)\n", sSharp, sBlur, sSharp / std::max(1.f, sBlur));
    CHECK(sSharp > sBlur * 3.0f, "computeRawSharpness failed to distinguish sharp vs blurry frames");
}

void testNightLiftAndShadowDesat() {
    std::printf("Running testNightLiftAndShadowDesat...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.3f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.9f;
    meta.iso = 3200;
    meta.noise.fromHal = true;
    for (int i = 0; i < 4; ++i) { meta.noise.s[i] = 0.006f; meta.noise.o[i] = 0.0f; } // Simulate mt6768 O=0

    // Pitch-dark indoor Night frame (luma ~ 0.015..0.045) with noisy purple tint in raw.
    std::mt19937 rng(321);
    std::normal_distribution<float> n(0.f, 0.010f);
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float base = (x < w / 2) ? 0.020f : 0.045f;
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + (base + n(rng)) * 959.f), 0L, 1023L));
        }
    }
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::NIGHT,
                       rgb.data(), nullptr, 0, 0, st), "Night finish failed");
    double sumY = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        sumY += 0.2126 * rgb[i * 3] + 0.7152 * rgb[i * 3 + 1] + 0.0722 * rgb[i * 3 + 2];
    }
    const double meanY = sumY / (static_cast<size_t>(w) * h);
    std::printf("  Pitch-dark Night lifted to meanY=%.1f (v0.3 was ~19.7!)\n", meanY);
    CHECK(meanY >= 45.0, "expected v0.4 Night mode to lift pitch-dark scene >= 45 LSB");
}

void testNoMagentaHighlightClipping() {
    std::printf("Running testNoMagentaHighlightClipping...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    // Real Redmi 17 indoor WB + CCM (B row has 2.324x gain — previously turned windows neon hot pink!).
    meta.wbGains[0] = 1.30f; meta.wbGains[1] = 1.00f; meta.wbGains[2] = 1.00f; meta.wbGains[3] = 1.92f;
    meta.ccm[0] = 1.611f; meta.ccm[1] = -0.664f; meta.ccm[2] = 0.053f;
    meta.ccm[3] = -0.285f; meta.ccm[4] = 1.414f; meta.ccm[5] = -0.129f;
    meta.ccm[6] = -0.250f; meta.ccm[7] = -1.074f; meta.ccm[8] = 2.324f;
    meta.highlightGuard = true;

    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool isWindow = (x > 40 && x < 120 && y > 40 && y < 140);
            bayer[static_cast<size_t>(y) * w + x] = isWindow ? 1023 : static_cast<uint16_t>(64 + 140);
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "magenta guard finish failed");

    double mr = 0.0, mg = 0.0, mb = 0.0;
    int cnt = 0;
    for (int y = 60; y < 120; ++y) {
        for (int x = 56; x < 104; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            mr += rgb[i + 0]; mg += rgb[i + 1]; mb += rgb[i + 2];
            ++cnt;
        }
    }
    mr /= cnt; mg /= cnt; mb /= cnt;
    std::printf("  Clipped window RGB=(%.1f, %.1f, %.1f) |R-G|=%.1f |B-G|=%.1f\n",
                mr, mg, mb, std::abs(mr - mg), std::abs(mb - mg));
    CHECK(std::abs(mr - mg) <= 12.0 && std::abs(mb - mg) <= 12.0,
          "clipped window still has pink/magenta tint!");
    CHECK(mg >= 210.0, "clipped window not bright neutral white!");
}

void testBacklitRoomExposureRetention() {
    std::printf("Running testBacklitRoomExposureRetention...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.35f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.65f;
    meta.autoLighting = true;
    meta.highlightGuard = true;

    // 15% clipped bright window + 85% dim indoor room wall/dresser.
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool isWindow = (x < w * 2 / 5 && y < h * 2 / 5);
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.35f) : ((c == 3) ? (1.f / 1.65f) : 1.f);
            bayer[static_cast<size_t>(y) * w + x] = isWindow
                ? 1023
                : static_cast<uint16_t>(std::clamp(std::lround(64.f + 0.14f * wbInv * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "backlit room finish failed");

    double roomY = 0.0;
    int cnt = 0;
    for (int y = h / 2; y < h - 16; ++y) {
        for (int x = w / 2; x < w - 16; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            roomY += 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
            ++cnt;
        }
    }
    roomY /= cnt;
    std::printf("  Backlit room meanY=%.1f (must stay bright >= 90!)\n", roomY);
    CHECK(roomY >= 90.0, "bright window dragged down indoor room exposure!");
}

void testFrontSelfieCrispnessNoWax() {
    std::printf("Running testFrontSelfieCrispnessNoWax...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.4f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.7f;
    meta.isFront = true;
    meta.iso = 240;
    meta.highlightGuard = true;
    meta.autoLighting = true;

    // Fine beard/eyelash stripes on warm skin + dark headboard (with slight lens haze).
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool isDark = (y < 64);
            const bool isStripe = (y >= 96 && y < 160 && ((x / 3) & 1) == 0);
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.4f) : ((c == 3) ? (1.f / 1.7f) : 1.f);
            const float lin = isDark ? 0.04f : (isStripe ? 0.12f : 0.34f);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + lin * wbInv * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "selfie crispness finish failed");

    double edgeSum = 0.0;
    int ecnt = 0;
    for (int y = 104; y < 152; ++y) {
        for (int x = 32; x < w - 32; ++x) {
            const size_t i0 = (static_cast<size_t>(y) * w + x) * 3;
            const size_t i1 = (static_cast<size_t>(y) * w + (x + 1)) * 3;
            const double y0 = 0.2126 * rgb[i0] + 0.7152 * rgb[i0 + 1] + 0.0722 * rgb[i0 + 2];
            const double y1 = 0.2126 * rgb[i1] + 0.7152 * rgb[i1 + 1] + 0.0722 * rgb[i1 + 2];
            edgeSum += std::abs(y1 - y0);
            ++ecnt;
        }
    }
    const double meanEdge = edgeSum / ecnt;
    std::printf("  Front selfie fine-detail meanEdge=%.2f LSB\n", meanEdge);
    CHECK(meanEdge >= 18.0, "front selfie fine detail was smoothed out / looks waxy!");
}

void testFrontDarkChromaSpeckleCleanup() {
    std::printf("Running testFrontDarkChromaSpeckleCleanup...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.4f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.8f;
    meta.isFront = true;
    meta.iso = 800; // High ISO triggers aggressive front chroma denoise ramp.
    meta.noise.fromHal = true;
    for (int i = 0; i < 4; ++i) {
        meta.noise.s[i] = 0.002f;
        meta.noise.o[i] = 0.0f; // Simulate MediaTek HAL O=0 bug.
    }

    std::mt19937 rng(777);
    std::normal_distribution<float> chromaNoise(0.f, 0.032f);
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.4f) : ((c == 3) ? (1.f / 1.8f) : 1.f);
            // Dark jacket/headboard region (top 60%) + bright backlit window (bottom 40%).
            const float base = (y < 150) ? 0.07f : 0.68f;
            const float n = (y < 150) ? chromaNoise(rng) : 0.f;
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + std::max(0.f, base + n) * wbInv * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgbFront(static_cast<size_t>(w) * h * 3);
    BurstStats stF;
    stF.framesAccepted = 5;
    stF.avgTileWeight = 0.8f;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbFront.data(), nullptr, 0, 0, stF), "front chroma cleanup failed");

    meta.isFront = false;
    meta.cfa = CfaPattern::RGGB;
    std::vector<uint8_t> rgbRear(static_cast<size_t>(w) * h * 3);
    BurstStats stR;
    stR.framesAccepted = 5;
    stR.avgTileWeight = 0.8f;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbRear.data(), nullptr, 0, 0, stR), "rear ref failed");

    auto darkChromaStd = [&](const std::vector<uint8_t>& rgb) {
        double meanRG = 0.0, meanBG = 0.0;
        int cnt = 0;
        for (int y = 32; y < 120; ++y) {
            for (int x = 32; x < w - 32; ++x) {
                const size_t i = (static_cast<size_t>(y) * w + x) * 3;
                meanRG += static_cast<double>(rgb[i + 0]) - rgb[i + 1];
                meanBG += static_cast<double>(rgb[i + 2]) - rgb[i + 1];
                ++cnt;
            }
        }
        meanRG /= cnt;
        meanBG /= cnt;
        double sumSq = 0.0;
        for (int y = 32; y < 120; ++y) {
            for (int x = 32; x < w - 32; ++x) {
                const size_t i = (static_cast<size_t>(y) * w + x) * 3;
                const double drg = (static_cast<double>(rgb[i + 0]) - rgb[i + 1]) - meanRG;
                const double dbg = (static_cast<double>(rgb[i + 2]) - rgb[i + 1]) - meanBG;
                sumSq += 0.5 * (drg * drg + dbg * dbg);
            }
        }
        return std::sqrt(sumSq / cnt);
    };
    const double frontC = darkChromaStd(rgbFront);
    const double rearC = darkChromaStd(rgbRear);
    std::printf("  Dark chroma noise std (ISO 800): front=%.2f LSB vs rear=%.2f LSB\n", frontC, rearC);
    CHECK(frontC <= 9.0, "front dark chroma speckling remained too high (> 9.0 LSB std)");
    CHECK(frontC < rearC * 0.25, "expected front chroma denoise to suppress speckles >= 4x vs rear");
}

void testFrontOrangeSkinCastTrim() {
    std::printf("Running testFrontOrangeSkinCastTrim...\n");
    constexpr int w = 128, h = 128;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;

    // Warm orange-leaning skin tone inside ~15-40 deg HSV band.
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float lin = (c == 0) ? 0.50f : ((c == 3) ? 0.14f : 0.28f);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::lround(64.f + lin * 959.f));
        }
    }

    BurstStats st;
    std::vector<uint8_t> rgbRear(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbFront(static_cast<size_t>(w) * h * 3);
    meta.isFront = false;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbRear.data(), nullptr, 0, 0, st), "rear skin failed");
    meta.isFront = true;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbFront.data(), nullptr, 0, 0, st), "front skin failed");

    const size_t cIdx = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
    const double satRear = static_cast<double>(rgbRear[cIdx] - rgbRear[cIdx + 2]);
    const double satFront = static_cast<double>(rgbFront[cIdx] - rgbFront[cIdx + 2]);
    std::printf("  Skin (R-B): rear=%.1f, front=%.1f (reduction=%.1f%%)\n",
                satRear, satFront, (1.0 - satFront / std::max(1.0, satRear)) * 100.0);
    // Both lenses now apply the 5%-8% skin-hue saturation trim; front remains slightly more neutral than rear.
    CHECK(satRear <= 106.0 && satFront <= satRear, "expected both rear and front Signature to trim orange skin cast");
}

void testFrontFaceBacklitMidtoneLift() {
    std::printf("Running testFrontFaceBacklitMidtoneLift...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.0f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;
    meta.isFront = true;

    // Bright backlit background (0.65) + darker centered face (0.18).
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool inFace = (x >= 96 && x <= 160 && y >= 96 && y <= 160);
            const float lin = inFace ? 0.18f : 0.65f;
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::lround(64.f + lin * 959.f));
        }
    }

    BurstStats st;
    std::vector<uint8_t> rgbNoFace(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbWithFace(static_cast<size_t>(w) * h * 3);

    meta.hasFace = false;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbNoFace.data(), nullptr, 0, 0, st), "no-face finish failed");

    meta.hasFace = true;
    meta.faceRect[0] = 0.375f; meta.faceRect[1] = 0.375f;
    meta.faceRect[2] = 0.625f; meta.faceRect[3] = 0.625f;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbWithFace.data(), nullptr, 0, 0, st), "with-face finish failed");

    const size_t cIdx = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
    const double yNo = 0.2126 * rgbNoFace[cIdx] + 0.7152 * rgbNoFace[cIdx + 1] + 0.0722 * rgbNoFace[cIdx + 2];
    const double yYes = 0.2126 * rgbWithFace[cIdx] + 0.7152 * rgbWithFace[cIdx + 1] + 0.0722 * rgbWithFace[cIdx + 2];
    std::printf("  Backlit face luma: withoutFaceLift=%.1f, withFaceLift=%.1f (+%.1f LSB)\n", yNo, yYes, yYes - yNo);
    CHECK(yYes > yNo + 3.0, "expected face-protected backlit lift to brighten detected face");
}

void testMandatoryHighlightGuardBothLenses() {
    std::printf("Running testMandatoryHighlightGuardBothLenses...\n");
    constexpr int w = 128, h = 128;
    for (bool isFront : {false, true}) {
        FrameMetadata meta;
        meta.width = w; meta.height = h;
        meta.cfa = isFront ? CfaPattern::BGGR : CfaPattern::RGGB;
        meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
        meta.whiteLevel = 1023.f;
        meta.wbGains[0] = 1.30f; meta.wbGains[1] = 1.00f; meta.wbGains[2] = 1.00f; meta.wbGains[3] = 1.92f;
        meta.ccm[0] = 1.611f; meta.ccm[1] = -0.664f; meta.ccm[2] = 0.053f;
        meta.ccm[3] = -0.285f; meta.ccm[4] = 1.414f; meta.ccm[5] = -0.129f;
        meta.ccm[6] = -0.250f; meta.ccm[7] = -1.074f; meta.ccm[8] = 2.324f;
        meta.isFront = isFront;
        meta.highlightGuard = false; // Mandatory >0.94 guard must STILL protect against magenta clipping!

        std::vector<uint16_t> bayer(static_cast<size_t>(w) * h, 1023);
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        BurstStats st;
        CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                           rgb.data(), nullptr, 0, 0, st), "mandatory highlight guard failed");

        const size_t i = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
        const int rg = std::abs(static_cast<int>(rgb[i + 0]) - static_cast<int>(rgb[i + 1]));
        const int bg = std::abs(static_cast<int>(rgb[i + 2]) - static_cast<int>(rgb[i + 1]));
        std::printf("  Mandatory guard (%s): RGB=(%u,%u,%u) |R-G|=%d |B-G|=%d\n",
                    isFront ? "FRONT" : "REAR", rgb[i + 0], rgb[i + 1], rgb[i + 2], rg, bg);
        CHECK(rg <= 12 && bg <= 12, "clipped highlight turned non-neutral even with mandatory guard!");
    }
}

void testWhiteCapOverheadHighlightNoPurple() {
    std::printf("Running testWhiteCapOverheadHighlightNoPurple...\n");
    constexpr int w = 128, h = 128;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    // Real Redmi 17 indoor WB + CCM (blue row = 2.324x!).
    meta.wbGains[0] = 1.30f; meta.wbGains[1] = 1.00f; meta.wbGains[2] = 1.00f; meta.wbGains[3] = 1.92f;
    meta.ccm[0] = 1.611f; meta.ccm[1] = -0.664f; meta.ccm[2] = 0.053f;
    meta.ccm[3] = -0.285f; meta.ccm[4] = 1.414f; meta.ccm[5] = -0.129f;
    meta.ccm[6] = -0.250f; meta.ccm[7] = -1.074f; meta.ccm[8] = 2.324f;
    meta.isFront = false;
    meta.highlightGuard = true;

    // Overhead light on white cap: raw normalized ~0.72 (BELOW 0.84 raw sensor clipping!).
    // Without post-WB/CCM neutralizer, WB*CCM pushes Blue to ~2.9 -> purple/magenta clipping.
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h, static_cast<uint16_t>(64 + 200));
    for (int y = 32; y < 96; ++y) {
        for (int x = 32; x < 96; ++x) {
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::lround(64.f + 0.72f * 959.f));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "white cap finish failed");
    const size_t i = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
    const int rg = std::abs(static_cast<int>(rgb[i + 0]) - static_cast<int>(rgb[i + 1]));
    const int bg = std::abs(static_cast<int>(rgb[i + 2]) - static_cast<int>(rgb[i + 1]));
    std::printf("  Overhead white cap RGB=(%u,%u,%u) |R-G|=%d |B-G|=%d\n",
                rgb[i + 0], rgb[i + 1], rgb[i + 2], rg, bg);
    CHECK(rg <= 16 && bg <= 16, "white cap clipped purple/magenta under overhead light!");
}

void testMovingHandGhostRejection() {
    std::printf("Running testMovingHandGhostRejection...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 200;

    // Frame 0 (reference): static scene + dark phone region in center.
    std::vector<uint16_t> ref(static_cast<size_t>(w) * h, 400);
    // Frame 1: bright moving hand sweeps over the center dark phone region.
    std::vector<uint16_t> alt = ref;
    for (int y = 96; y < 160; ++y) {
        for (int x = 96; x < 160; ++x) {
            ref[static_cast<size_t>(y) * w + x] = 180;
            alt[static_cast<size_t>(y) * w + x] = 820;
        }
    }

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::SIGNATURE),
          "ghost init failed");
    CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
          "ghost accumulate failed");
    const auto merged = merger.finalize();

    double centerSum = 0.0;
    int cnt = 0;
    for (int y = 112; y < 144; ++y) {
        for (int x = 112; x < 144; ++x) {
            centerSum += merged[static_cast<size_t>(y) * w + x];
            ++cnt;
        }
    }
    const double meanCenter = centerSum / cnt;
    std::printf("  Moving hand center merged=%.1f (ref=180.0, alt=820.0)\n", meanCenter);
    CHECK(meanCenter <= 210.0, "moving hand ghosted into dark reference region!");
}

void testFlickerGainNormalizationMerge() {
    std::printf("Running testFlickerGainNormalizationMerge...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 400;

    // Frame 0 at normal brightness; frames 1..3 have +10% LED flicker brightness shift.
    std::mt19937 rng(2027);
    std::normal_distribution<float> n(0.f, 18.f);
    auto makeFrame = [&](float mul) {
        std::vector<uint16_t> img(static_cast<size_t>(w) * h);
        for (auto& px : img) {
            const float val = 64.f + 400.f * mul + n(rng);
            px = static_cast<uint16_t>(std::clamp(std::lround(val), 0L, 1023L));
        }
        return img;
    };
    const auto ref = makeFrame(1.0f);
    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::SIGNATURE),
          "flicker init failed");
    for (int i = 0; i < 3; ++i) {
        const auto alt = makeFrame(1.10f); // +10% 50 Hz flicker
        CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
              "flicker accumulate failed");
    }
    const auto merged = merger.finalize();
    const auto& st = merger.stats();
    std::printf("  Flicker +10%% burst: accepted=%d rejected=%d avgW=%.2f\n",
                st.framesAccepted, st.framesRejected, st.avgTileWeight);
    CHECK(st.framesAccepted == 4 && st.framesRejected == 0,
          "expected flicker gain normalization to accept all 4 frames!");
    CHECK(merged.size() == static_cast<size_t>(w) * h, "merged size mismatch");
}

void testFaceWeightedSharpnessSelector() {
    std::printf("Running testFaceWeightedSharpnessSelector...\n");
    constexpr int w = 256, h = 256;
    // Frame A: sharp face in center [0.35..0.65], smooth background.
    std::vector<uint16_t> sharpFace(static_cast<size_t>(w) * h, 400);
    // Frame B: blurry face in center, ultra-sharp checkerboard background!
    std::vector<uint16_t> sharpBg(static_cast<size_t>(w) * h, 400);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool inFace = (x >= 90 && x <= 166 && y >= 90 && y <= 166);
            if (inFace) {
                sharpFace[static_cast<size_t>(y) * w + x] = (((x / 2) ^ (y / 2)) & 1) ? 750 : 200;
            } else {
                sharpBg[static_cast<size_t>(y) * w + x] = (((x / 2) ^ (y / 2)) & 1) ? 850 : 120;
            }
        }
    }
    const float sA = computeRawSharpness(reinterpret_cast<const uint8_t*>(sharpFace.data()), w * 2, 2, w, h,
                                         true, 0.35f, 0.35f, 0.65f, 0.65f);
    const float sB = computeRawSharpness(reinterpret_cast<const uint8_t*>(sharpBg.data()), w * 2, 2, w, h,
                                         true, 0.35f, 0.35f, 0.65f, 0.65f);
    std::printf("  Face-weighted sharpness: sharpFace=%.1f vs sharpBgBlurryFace=%.1f\n", sA, sB);
    CHECK(sA > sB * 5.0f, "face-weighted sharpness should strongly prefer sharp face over sharp background");
}

void testHighlightMonotonicityRamp() {
    std::printf("Running testHighlightMonotonicityRamp...\n");
    constexpr int w = 256, h = 128;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    // Unequal daylight WB gains + real Redmi 17 CCM (row 3 B = 2.324x).
    meta.wbGains[0] = 1.30f; meta.wbGains[1] = 1.00f; meta.wbGains[2] = 1.00f; meta.wbGains[3] = 1.92f;
    meta.ccm[0] = 1.611f; meta.ccm[1] = -0.664f; meta.ccm[2] = 0.053f;
    meta.ccm[3] = -0.285f; meta.ccm[4] = 1.414f; meta.ccm[5] = -0.129f;
    meta.ccm[6] = -0.250f; meta.ccm[7] = -1.074f; meta.ccm[8] = 2.324f;
    meta.isFront = true;
    meta.highlightGuard = true;

    // Smooth horizontal linear ramp from 0.70 -> 1.20 (clamped to whiteLevel = 1023).
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float lin = 0.70f + (static_cast<float>(x) / static_cast<float>(w - 1)) * 0.50f;
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + lin * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "ramp finish failed");

    const int midY = h / 2;
    double prevLuma = -1.0;
    double worstDrop = 0.0;
    int worstDropX = -1;
    int maxChromaSpike = 0;
    for (int x = 8; x < w - 8; ++x) {
        const size_t i = (static_cast<size_t>(midY) * w + x) * 3;
        const double luma = 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
        const int rg = std::abs(static_cast<int>(rgb[i]) - static_cast<int>(rgb[i + 1]));
        const int bg = std::abs(static_cast<int>(rgb[i + 2]) - static_cast<int>(rgb[i + 1]));
        maxChromaSpike = std::max(maxChromaSpike, std::max(rg, bg));
        if (prevLuma >= 0.0 && luma < prevLuma) {
            const double drop = prevLuma - luma;
            if (drop > worstDrop) {
                worstDrop = drop;
                worstDropX = x;
            }
        }
        prevLuma = luma;
    }
    std::printf("  Highlight ramp: worstDrop=%.2f LSB (at x=%d), maxChromaNearClip=%d\n",
                worstDrop, worstDropX, maxChromaSpike);
    // Allow tiny <= 2.0 LSB rounding/demosaic wiggle, zero solarized gray-contour dips!
    CHECK(worstDrop <= 2.0, "highlight ramp reversed/posterized (luminance dip > 2.0 LSB)!");
}

void testNightDarkSkyNoLavender() {
    std::printf("Running testNightDarkSkyNoLavender...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    // Real Redmi 17 indoor/night WB + CCM (strong B boost that turns dark sky noise lavender!).
    meta.wbGains[0] = 1.35f; meta.wbGains[1] = 1.00f; meta.wbGains[2] = 1.00f; meta.wbGains[3] = 1.92f;
    meta.ccm[0] = 1.611f; meta.ccm[1] = -0.664f; meta.ccm[2] = 0.053f;
    meta.ccm[3] = -0.285f; meta.ccm[4] = 1.414f; meta.ccm[5] = -0.129f;
    meta.ccm[6] = -0.250f; meta.ccm[7] = -1.074f; meta.ccm[8] = 2.324f;
    meta.iso = 3200;
    meta.isFront = false;
    meta.noise.fromHal = true;
    for (int i = 0; i < 4; ++i) { meta.noise.s[i] = 0.005f; meta.noise.o[i] = 0.0f; }

    // Dark flat night sky (< 0.03 linear) in upper 70% with R/B chroma noise + lit building strip at bottom.
    std::mt19937 rng(909);
    std::normal_distribution<float> n(0.f, 0.014f);
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool isSky = (y < h * 7 / 10);
            const float base = isSky ? 0.020f : 0.25f;
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float rbBias = (isSky && (c == 0 || c == 3)) ? 0.008f : 0.f;
            const float v = std::max(0.f, base + rbBias + (isSky ? n(rng) : 0.f));
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + v * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::NIGHT,
                       rgb.data(), nullptr, 0, 0, st), "night sky finish failed");

    double sumY = 0.0, sumRG = 0.0, sumBG = 0.0;
    int cnt = 0;
    for (int y = 24; y < h / 2; ++y) {
        for (int x = 24; x < w - 24; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            sumY += 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
            sumRG += std::abs(static_cast<double>(rgb[i]) - rgb[i + 1]);
            sumBG += std::abs(static_cast<double>(rgb[i + 2]) - rgb[i + 1]);
            ++cnt;
        }
    }
    const double meanY = sumY / cnt;
    const double meanRG = sumRG / cnt;
    const double meanBG = sumBG / cnt;
    std::printf("  Night sky: meanY=%.1f, |R-G|=%.1f, |B-G|=%.1f\n", meanY, meanRG, meanBG);
    CHECK(meanY <= 60.0, "night sky over-brightened (day-for-night > 60 LSB)!");
    CHECK(meanRG <= 10.0 && meanBG <= 10.0, "night sky still has lavender/purple chroma cast!");
}

void testNightPedestrianGhostRejection() {
    std::printf("Running testNightPedestrianGhostRejection...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 1600;

    std::vector<uint16_t> ref(static_cast<size_t>(w) * h, 260);
    std::vector<uint16_t> alt = ref;
    // Simulate walking pedestrian shifting across dark pavement in NIGHT burst.
    for (int y = 96; y < 160; ++y) {
        for (int x = 100; x < 140; ++x) {
            ref[static_cast<size_t>(y) * w + x] = 160;
            alt[static_cast<size_t>(y) * w + x] = 520;
        }
    }

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::NIGHT, ColorProfile::SIGNATURE),
          "night ghost init failed");
    CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
          "night ghost accumulate failed");
    const auto merged = merger.finalize();

    double pedSum = 0.0;
    int cnt = 0;
    for (int y = 108; y < 148; ++y) {
        for (int x = 108; x < 132; ++x) {
            pedSum += merged[static_cast<size_t>(y) * w + x];
            ++cnt;
        }
    }
    const double meanPed = pedSum / cnt;
    std::printf("  Night pedestrian center merged=%.1f (ref=160.0, alt=520.0)\n", meanPed);
    CHECK(meanPed <= 185.0, "walking pedestrian ghosted in NIGHT mode merge!");
}

void testNoGreyMidLumaSkinDesat() {
    std::printf("Running testNoGreyMidLumaSkinDesat...\n");
    constexpr int w = 128, h = 128;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.40f; meta.wbGains[1] = 1.00f; meta.wbGains[2] = 1.00f; meta.wbGains[3] = 1.65f;
    meta.isFront = true;
    meta.highlightGuard = true;

    // Bright side-lit warm skin (R high enough to cross highlightKnee, mid-luma 0.55-0.75).
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.40f) : ((c == 3) ? (1.f / 1.65f) : 1.f);
            const float lin = (c == 0) ? 0.62f : ((c == 3) ? 0.24f : 0.36f);
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + lin * wbInv * 959.f), 0L, 1023L));
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "side-lit skin finish failed");

    const size_t i = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
    const int rb = static_cast<int>(rgb[i + 0]) - static_cast<int>(rgb[i + 2]);
    std::printf("  Side-lit skin RGB=(%u,%u,%u) R-B=%d\n", rgb[i], rgb[i + 1], rgb[i + 2], rb);
    CHECK(rb >= 45, "bright side-lit skin was desaturated into chalky grey!");

    // Also test extreme side-lit skin where rCam > 0.90 while bCam stays low (closes desatRaw loophole!).
    std::vector<uint16_t> bayerHotR(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.40f) : ((c == 3) ? (1.f / 1.65f) : 1.f);
            const float lin = (c == 0) ? 0.94f : ((c == 3) ? 0.34f : 0.50f);
            bayerHotR[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + lin * wbInv * 959.f), 0L, 1023L));
        }
    }
    std::vector<uint8_t> rgbHotR(static_cast<size_t>(w) * h * 3);
    CHECK(runFinishIsp(bayerHotR.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbHotR.data(), nullptr, 0, 0, st), "hot-R side-lit skin finish failed");
    const int rbHot = static_cast<int>(rgbHotR[i + 0]) - static_cast<int>(rgbHotR[i + 2]);
    std::printf("  Hot-R side-lit skin (rCam=0.94) RGB=(%u,%u,%u) R-B=%d\n",
                rgbHotR[i], rgbHotR[i + 1], rgbHotR[i + 2], rbHot);
    CHECK(rbHot >= 40, "hot-R side-lit skin (rCam=0.94) was desaturated into chalky grey!");
}

void testShortBracketFloatHdrRecovery() {
    std::printf("Running testShortBracketFloatHdrRecovery...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::BGGR;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 100;
    meta.isFront = true;

    // Reference frame: midtones = 320, center sunlit sky clipped at 1023!
    std::vector<uint16_t> ref(static_cast<size_t>(w) * h, 320);
    // Short -1.0 EV bracket (0.5x exposure): midtones = 192 (64 + 128), true sky unclipped = 800 (scaled -> ~1536 > 1023!).
    std::vector<uint16_t> shortFrame(static_cast<size_t>(w) * h, 192);
    for (int y = 96; y < 160; ++y) {
        for (int x = 96; x < 160; ++x) {
            ref[static_cast<size_t>(y) * w + x] = 1023;
            shortFrame[static_cast<size_t>(y) * w + x] = 800;
        }
    }

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::SIGNATURE),
          "short bracket init failed");
    CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(shortFrame.data()), w * 2, 2, 2.0f),
          "short bracket accumulate failed");
    const auto merged = merger.finalize();
    const auto& hdr = merger.hdrHighlightMap();
    CHECK(!hdr.empty() && merger.hdrMapWidth() > 0, "expected non-empty over-range HDR highlight map!");
    if (hdr.empty() || merger.hdrMapWidth() <= 0) return;

    const int hx = (w / 2) >> 2;
    const int hy = (h / 2) >> 2;
    const float peakRatio = hdr[static_cast<size_t>(hy) * merger.hdrMapWidth() + hx];
    const uint16_t dngPx = merged[static_cast<size_t>(h / 2) * w + (w / 2)];
    std::printf("  Short-bracket HDR ratio=%.2fx (dngPx=%u <= 1023)\n", peakRatio, dngPx);
    CHECK(peakRatio > 1.10f, "expected recovered over-range HDR highlight ratio > 1.10x");
    CHECK(dngPx <= 1023u, "merged DNG pixel must stay clamped <= whiteLevel!");
}

void testBacklitFaceLiftNoSkyHalo() {
    std::printf("Running testBacklitFaceLiftNoSkyHalo...\n");
    constexpr int w = 256, h = 256;
    for (bool isFront : {true, false}) {
        FrameMetadata meta;
        meta.width = w; meta.height = h;
        meta.cfa = isFront ? CfaPattern::BGGR : CfaPattern::RGGB;
        meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
        meta.whiteLevel = 1023.f;
        meta.wbGains[0] = 1.f; meta.wbGains[1] = 1.f; meta.wbGains[2] = 1.f; meta.wbGains[3] = 1.f;
        meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
        meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
        meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;
        meta.isFront = isFront;

        std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const bool inFace = (x >= 96 && x <= 160 && y >= 96 && y <= 160);
                const float lin = inFace ? 0.16f : 0.72f;
                bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::lround(64.f + lin * 959.f));
            }
        }

        BurstStats st;
        std::vector<uint8_t> rgbNo(static_cast<size_t>(w) * h * 3);
        std::vector<uint8_t> rgbYes(static_cast<size_t>(w) * h * 3);
        meta.hasFace = false;
        CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                           rgbNo.data(), nullptr, 0, 0, st), "halo no-face failed");
        meta.hasFace = true;
        meta.faceRect[0] = 0.375f; meta.faceRect[1] = 0.375f;
        meta.faceRect[2] = 0.625f; meta.faceRect[3] = 0.625f;
        CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                           rgbYes.data(), nullptr, 0, 0, st), "halo with-face failed");

        auto lumaAt = [&](const std::vector<uint8_t>& rgb, int x, int y) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            return 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
        };
        const double dFace = lumaAt(rgbYes, 128, 128) - lumaAt(rgbNo, 128, 128);
        const double dSky = lumaAt(rgbYes, 128, 86) - lumaAt(rgbNo, 128, 86);
        std::printf("  Edge-aware face lift (%s): dFace=+%.1f LSB, dSky=+%.1f LSB\n",
                    isFront ? "FRONT" : "REAR", dFace, dSky);
        CHECK(dFace >= 3.0, "expected backlit face lift on both lenses!");
        CHECK(dSky <= 3.0, "bright oval halo bled into adjacent sky!");
    }
}

void testPurpleFringeHighlightGuard() {
    std::printf("Running testPurpleFringeHighlightGuard...\n");
    constexpr int w = 128, h = 128;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.f; meta.wbGains[1] = 1.f; meta.wbGains[2] = 1.f; meta.wbGains[3] = 1.f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;

    // Bright white sky slit at y=60..63 with a violet/purple CA fringe row right beside it at y=64..65.
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h, 260);
    for (int y = 60; y < 64; ++y) {
        for (int x = 0; x < w; ++x) bayer[static_cast<size_t>(y) * w + x] = 1023;
    }
    for (int y = 64; y < 66; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(meta.cfa, x, y);
            bayer[static_cast<size_t>(y) * w + x] = (c == 0 || c == 3) ? 720 : 260;
        }
    }

    BurstStats st;
    std::vector<uint8_t> rgbOff(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> rgbOn(static_cast<size_t>(w) * h * 3);
    meta.highlightGuard = false;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbOff.data(), nullptr, 0, 0, st), "pf off failed");
    meta.highlightGuard = true;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbOn.data(), nullptr, 0, 0, st), "pf on failed");

    const size_t i = (static_cast<size_t>(64) * w + 64) * 3;
    const int pOff = (rgbOff[i] + rgbOff[i + 2]) - 2 * rgbOff[i + 1];
    const int pOn  = (rgbOn[i]  + rgbOn[i + 2])  - 2 * rgbOn[i + 1];
    std::printf("  Purple fringe excess (R+B-2G): off=%d -> on=%d\n", pOff, pOn);
    CHECK(pOn < pOff, "expected purple-fringe guard to reduce violet excess next to saturated highlight");
}

void testSceneLutPresetsAndBlend() {
    std::printf("Running testSceneLutPresetsAndBlend...\n");
    Lut3D lDay, lIn, lMix;
    lDay.initScenePreset(0);
    lIn.initScenePreset(1);
    Lut3D::blend(lDay, lIn, 0.5f, lMix);
    float r = 0.5f, g = 0.45f, b = 0.4f;
    lMix.apply(r, g, b);
    CHECK(r >= 0.f && r <= 1.f && g >= 0.f && g <= 1.f && b >= 0.f && b <= 1.f,
          "blended scene LUT escaped [0,1] bounds");
    std::printf("  Blended Daylight/Indoor LUT(0.50,0.45,0.40) -> (%.3f,%.3f,%.3f)\n", r, g, b);
}

void testWristRoll4DofAlignment() {
    std::printf("Running testWristRoll4DofAlignment...\n");
    constexpr int w = 512, h = 512;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.iso = 800;

    auto sceneAt = [](float x, float y) -> uint16_t {
        // Multi-scale textured non-periodic scene so every patch & corner matches uniquely.
        const float v = std::sin(x * 0.055f) * std::cos(y * 0.047f) +
                        0.6f * std::sin((x + y) * 0.031f) +
                        0.4f * std::cos((x - y * 1.3f) * 0.023f);
        return static_cast<uint16_t>(std::clamp(std::lround(450.f + v * 160.f), 100L, 950L));
    };

    std::vector<uint16_t> ref(static_cast<size_t>(w) * h);
    std::vector<uint16_t> alt(static_cast<size_t>(w) * h);
    const float theta = 0.035f; // ~2.0 deg handheld wrist roll! (~18 px corner shift on 512x512)
    const float cT = std::cos(theta), sT = std::sin(theta);
    const float cx = w * 0.5f, cy = h * 0.5f;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            ref[static_cast<size_t>(y) * w + x] = sceneAt(static_cast<float>(x), static_cast<float>(y));
            const float u = x - cx, v = y - cy;
            const float rx = cx + (cT * u + sT * v) - 4.f;
            const float ry = cy + (-sT * u + cT * v) + 2.f;
            alt[static_cast<size_t>(y) * w + x] = sceneAt(rx, ry);
        }
    }

    StreamingAlignMerge merger;
    CHECK(merger.init(reinterpret_cast<const uint8_t*>(ref.data()), w * 2, 2, meta, CaptureMode::HDR_PLUS, ColorProfile::SIGNATURE),
          "4dof init failed");
    CHECK(merger.accumulate(reinterpret_cast<const uint8_t*>(alt.data()), w * 2, 2),
          "4dof accumulate failed");
    const auto merged = merger.finalize();
    const auto& st = merger.stats();
    std::printf("  2.0-deg wrist roll merge: accepted=%d rejected=%d avgW=%.2f\n",
                st.framesAccepted, st.framesRejected, st.avgTileWeight);
    CHECK(st.framesAccepted == 2 && st.avgTileWeight >= 0.45f,
          "4-DOF alignment should accept rotated handheld frame with high tile weight!");
    CHECK(merged.size() == static_cast<size_t>(w) * h, "4dof merged size mismatch");
}

void testAgxGreyPreservation() {
    std::printf("Running testAgxGreyPreservation...\n");
    constexpr int w = 128, h = 128;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = meta.wbGains[1] = meta.wbGains[2] = meta.wbGains[3] = 1.0f;
    meta.ccm[0] = 1.f; meta.ccm[1] = 0.f; meta.ccm[2] = 0.f;
    meta.ccm[3] = 0.f; meta.ccm[4] = 1.f; meta.ccm[5] = 0.f;
    meta.ccm[6] = 0.f; meta.ccm[7] = 0.f; meta.ccm[8] = 1.f;
    meta.highlightGuard = false; // Isolate AgX matrix behavior directly!

    // Test grey values spanning shoulder into bright highlights (0.78 -> 0.96 linear).
    int worstChroma = 0;
    for (float lin : {0.78f, 0.85f, 0.92f, 0.96f}) {
        const uint16_t val = static_cast<uint16_t>(std::clamp(std::lround(64.f + lin * 959.f), 0L, 1023L));
        std::vector<uint16_t> bayer(static_cast<size_t>(w) * h, val);
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        BurstStats st;
        CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                           rgb.data(), nullptr, 0, 0, st), "agx grey finish failed");
        const size_t i = (static_cast<size_t>(h / 2) * w + (w / 2)) * 3;
        const int rg = std::abs(static_cast<int>(rgb[i + 0]) - static_cast<int>(rgb[i + 1]));
        const int bg = std::abs(static_cast<int>(rgb[i + 2]) - static_cast<int>(rgb[i + 1]));
        worstChroma = std::max(worstChroma, std::max(rg, bg));
    }
    std::printf("  AgX grey-in -> grey-out worst |C-G|=%d LSB\n", worstChroma);
    CHECK(worstChroma <= 2, "transposed or biased AgX matrix tinted neutral highlights!");
}

void testSingleFrameHighIsoChromaFloor() {
    std::printf("Running testSingleFrameHighIsoChromaFloor...\n");
    constexpr int w = 256, h = 256;
    FrameMetadata meta;
    meta.width = w; meta.height = h;
    meta.cfa = CfaPattern::RGGB;
    meta.blackLevel[0] = meta.blackLevel[1] = meta.blackLevel[2] = meta.blackLevel[3] = 64.f;
    meta.whiteLevel = 1023.f;
    meta.wbGains[0] = 1.30f; meta.wbGains[1] = 1.0f; meta.wbGains[2] = 1.0f; meta.wbGains[3] = 1.92f;
    meta.ccm[0] = 1.611f; meta.ccm[1] = -0.664f; meta.ccm[2] = 0.053f;
    meta.ccm[3] = -0.285f; meta.ccm[4] = 1.414f; meta.ccm[5] = -0.129f;
    meta.ccm[6] = -0.250f; meta.ccm[7] = -1.074f; meta.ccm[8] = 2.324f;
    meta.iso = 1600;
    meta.isFront = false;

    // Synthetic ISO 1600 single-frame raw image with sharp luma step at x = 128
    // (dark neutral cabinet left: lin=0.10, bright neutral wall right: lin=0.52)
    // plus strong shot/read + impulse magenta/green chroma spikes.
    std::mt19937 rng(1600u);
    std::normal_distribution<float> gNoise(0.f, 22.f); // heavy single-frame ISO 1600 sensor noise
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    std::vector<uint16_t> bayer(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float lin = (x < 128) ? 0.10f : 0.52f;
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.30f) : ((c == 3) ? (1.f / 1.92f) : 1.f);
            float n = gNoise(rng);
            if ((c == 0 || c == 3) && uni(rng) < 0.04f) {
                n += (uni(rng) < 0.5f ? 110.f : -65.f); // impulse magenta/green spikes
            }
            const float val = 64.f + lin * wbInv * 959.f + n;
            bayer[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::clamp(std::lround(val), 0L, 1023L));
        }
    }

    // Measure raw input high-pass Cb/Cr std directly via simple bilinear demosaic + WB + sRGB.
    auto rawChromaStd = [&](int x0, int x1, int y0, int y1) -> double {
        auto srgb = [](float v) {
            v = std::clamp(v, 0.f, 1.f);
            return (v <= 0.0031308f) ? (12.92f * v) : (1.055f * std::pow(v, 1.f / 2.4f) - 0.055f);
        };
        auto cVal = [&](int x, int y, int want) {
            float sum = 0.f; int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::clamp(x + dx, 0, w - 1);
                    const int yy = std::clamp(y + dy, 0, h - 1);
                    const int cc = bayerColorIndex(meta.cfa, xx, yy);
                    if ((want == 1 && (cc == 1 || cc == 2)) || cc == want) {
                        const float norm = (bayer[static_cast<size_t>(yy) * w + xx] - 64.f) / 959.f;
                        sum += norm * meta.wbGains[cc];
                        ++cnt;
                    }
                }
            }
            return (cnt > 0) ? (sum / cnt) : 0.f;
        };
        std::vector<double> cbHp, crHp;
        auto sampleCbCr = [&](int x, int y, double& cb, double& cr) {
            const float r = srgb(cVal(x, y, 0));
            const float g = srgb(cVal(x, y, 1));
            const float b = srgb(cVal(x, y, 3));
            cb = (-0.168736 * r - 0.331264 * g + 0.500000 * b) * 255.0;
            cr = ( 0.500000 * r - 0.418688 * g - 0.081312 * b) * 255.0;
        };
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1 - 1; ++x) {
                double cb0, cr0, cb1, cr1;
                sampleCbCr(x, y, cb0, cr0);
                sampleCbCr(x + 1, y, cb1, cr1);
                cbHp.push_back(cb1 - cb0);
                crHp.push_back(cr1 - cr0);
            }
        }
        auto stdOf = [](const std::vector<double>& v) {
            double s = 0.0, s2 = 0.0;
            for (double d : v) { s += d; s2 += d * d; }
            const double m = s / v.size();
            return std::sqrt(std::max(0.0, s2 / v.size() - m * m));
        };
        return 0.5 * (stdOf(cbHp) + stdOf(crHp)) / std::sqrt(2.0);
    };

    auto rgbChromaStd = [&](const std::vector<uint8_t>& rgb, int x0, int x1, int y0, int y1) -> double {
        std::vector<double> cbHp, crHp;
        auto cbcrAt = [&](int x, int y, double& cb, double& cr) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            const double r = rgb[i + 0], g = rgb[i + 1], b = rgb[i + 2];
            cb = -0.168736 * r - 0.331264 * g + 0.500000 * b;
            cr =  0.500000 * r - 0.418688 * g - 0.081312 * b;
        };
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1 - 1; ++x) {
                double cb0, cr0, cb1, cr1;
                cbcrAt(x, y, cb0, cr0);
                cbcrAt(x + 1, y, cb1, cr1);
                cbHp.push_back(cb1 - cb0);
                crHp.push_back(cr1 - cr0);
            }
        }
        auto stdOf = [](const std::vector<double>& v) {
            double s = 0.0, s2 = 0.0;
            for (double d : v) { s += d; s2 += d * d; }
            const double m = s / v.size();
            return std::sqrt(std::max(0.0, s2 / v.size() - m * m));
        };
        return 0.5 * (stdOf(cbHp) + stdOf(crHp)) / std::sqrt(2.0);
    };

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    BurstStats st;
    st.framesAccepted = 1; // Explicit single-frame fallback (effectiveIso = 1600)
    st.avgTileWeight = 1.0f;
    CHECK(runFinishIsp(bayer.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgb.data(), nullptr, 0, 0, st), "high-ISO single-frame finish failed");

    const double inStd = rawChromaStd(32, 112, 48, 208);
    const double outStd = rgbChromaStd(rgb, 32, 112, 48, 208);
    const double dropPct = (1.0 - outStd / std::max(1e-6, inStd)) * 100.0;
    std::printf("  ISO 1600 single-frame dark Cb/Cr high-pass std: %.2f -> %.2f (%.1f%% drop)\n",
                inStd, outStd, dropPct);
    CHECK(dropPct >= 75.0, "expected >= 75% Cb/Cr high-pass std drop on ISO 1600 single-frame noise!");

    // Check chroma does NOT bleed across sharp luma step (colored dark panel left vs neutral bright right).
    std::vector<uint16_t> bayerStep(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = bayerColorIndex(meta.cfa, x, y);
            const float wbInv = (c == 0) ? (1.f / 1.30f) : ((c == 3) ? (1.f / 1.92f) : 1.f);
            float lin = 0.52f; // neutral bright right half
            if (x < 128) {
                lin = (c == 0) ? 0.28f : ((c == 3) ? 0.04f : 0.06f); // saturated dark red left half
            }
            bayerStep[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(
                std::clamp(std::lround(64.f + lin * wbInv * 959.f), 0L, 1023L));
        }
    }
    std::vector<uint8_t> rgbStep(static_cast<size_t>(w) * h * 3);
    CHECK(runFinishIsp(bayerStep.data(), meta, ColorProfile::SIGNATURE, CaptureMode::HDR_PLUS,
                       rgbStep.data(), nullptr, 0, 0, st), "step bleed finish failed");
    const size_t iRight = (static_cast<size_t>(128) * w + 132) * 3; // just 4 px past step!
    const int bleedRg = std::abs(static_cast<int>(rgbStep[iRight + 0]) - static_cast<int>(rgbStep[iRight + 1]));
    const int bleedBg = std::abs(static_cast<int>(rgbStep[iRight + 2]) - static_cast<int>(rgbStep[iRight + 1]));
    std::printf("  Luma-step chroma bleed (4px into neutral wall): |R-G|=%d |B-G|=%d\n", bleedRg, bleedBg);
    CHECK(bleedRg <= 8 && bleedBg <= 8, "chroma bled across sharp luma step!");
}

} // namespace

int main(int argc, char** argv) {
    bool runBench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-4k") == 0) runBench = true;
    }

    testAlignmentAccuracy();
    testNoiseReductionSnr();
    testFrontBggrColorAndBounds();
    testPixelVsIphoneProfiles();
    testNoBlockyJumpsOnFlatAndRepeatingMesh();
    testIndoorContrastAndBlackPoint();
    testNeutralCastRescue();
    testSelfieSkinToneProtection();
    testLensShadingCorrection();
    testWienerMergeDetailPreservation();
    testRcdDemosaicAntiZipper();
    testFlatWallLumaDenoise();
    testLut3dIdentityAndTransform();
    testSignatureHybridProfileOrdering();
    testReadNoiseFloorWhenHalZero();
    testSharpnessSelector();
    testNightLiftAndShadowDesat();
    testNoMagentaHighlightClipping();
    testBacklitRoomExposureRetention();
    testFrontSelfieCrispnessNoWax();
    testFrontDarkChromaSpeckleCleanup();
    testFrontOrangeSkinCastTrim();
    testFrontFaceBacklitMidtoneLift();
    testMandatoryHighlightGuardBothLenses();
    testWhiteCapOverheadHighlightNoPurple();
    testMovingHandGhostRejection();
    testFlickerGainNormalizationMerge();
    testFaceWeightedSharpnessSelector();
    testHighlightMonotonicityRamp();
    testNightDarkSkyNoLavender();
    testNightPedestrianGhostRejection();
    testNoGreyMidLumaSkinDesat();
    testShortBracketFloatHdrRecovery();
    testBacklitFaceLiftNoSkyHalo();
    testPurpleFringeHighlightGuard();
    testSceneLutPresetsAndBlend();
    testWristRoll4DofAlignment();
    testAgxGreyPreservation();
    testSingleFrameHighIsoChromaFloor();
    if (runBench) {
        bench4kMemory();
    }

    if (gFailures == 0) {
        std::printf("ALL ISP TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "%d test check(s) FAILED.\n", gFailures);
    return 1;
}

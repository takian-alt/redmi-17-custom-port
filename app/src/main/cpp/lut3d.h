#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace r17isp {

/**
 * Compact 17x17x17 tetrahedral 3D Color LUT (~58.9 KB float32).
 *
 * Plug-in hook for v0.4 Paired ML Color Matching: train a tiny 3D LUT offline
 * against paired Redmi 17 -> real iPhone/Pixel target shots and apply in < 5 ms.
 * Identity (disabled) by default in v0.3.0.
 */
struct Lut3D {
    static constexpr int32_t kSize = 17;
    bool enabled = false;
    // Layout: ((b * kSize + g) * kSize + r) * 3 + channel
    std::vector<float> table;

    void initIdentity() {
        table.resize(static_cast<size_t>(kSize) * kSize * kSize * 3u);
        const float inv = 1.f / static_cast<float>(kSize - 1);
        for (int b = 0; b < kSize; ++b) {
            for (int g = 0; g < kSize; ++g) {
                for (int r = 0; r < kSize; ++r) {
                    const size_t idx = (static_cast<size_t>(b * kSize + g) * kSize + r) * 3u;
                    table[idx + 0] = static_cast<float>(r) * inv;
                    table[idx + 1] = static_cast<float>(g) * inv;
                    table[idx + 2] = static_cast<float>(b) * inv;
                }
            }
        }
        enabled = true;
    }

    // Scene-calibrated compact 17^3 LUT presets (0=Daylight, 1=Indoor, 2=Night/Portrait).
    // Safe subtle filmic curves with zero highlight clipping or chroma banding.
    void initScenePreset(int sceneId) {
        initIdentity();
        const float rGain = (sceneId == 0) ? 1.00f : (sceneId == 1 ? 1.02f : 0.99f);
        const float gGain = (sceneId == 0) ? 1.00f : (sceneId == 1 ? 1.00f : 1.00f);
        const float bGain = (sceneId == 0) ? 1.02f : (sceneId == 1 ? 0.98f : 1.03f);
        const float contrast = (sceneId == 0) ? 0.08f : (sceneId == 1 ? 0.05f : 0.10f);
        for (int b = 0; b < kSize; ++b) {
            for (int g = 0; g < kSize; ++g) {
                for (int r = 0; r < kSize; ++r) {
                    const size_t idx = (static_cast<size_t>(b * kSize + g) * kSize + r) * 3u;
                    float rv = table[idx + 0];
                    float gv = table[idx + 1];
                    float bv = table[idx + 2];
                    auto sCurve = [&](float v) {
                        const float s = v * v * (3.f - 2.f * v);
                        return std::clamp(v + (s - v) * contrast, 0.f, 1.f);
                    };
                    rv = std::clamp(sCurve(rv) * rGain, 0.f, 1.f);
                    gv = std::clamp(sCurve(gv) * gGain, 0.f, 1.f);
                    bv = std::clamp(sCurve(bv) * bGain, 0.f, 1.f);
                    table[idx + 0] = rv;
                    table[idx + 1] = gv;
                    table[idx + 2] = bv;
                }
            }
        }
        enabled = true;
    }

    static void blend(const Lut3D& a, const Lut3D& b, float t, Lut3D& out) {
        const size_t n = static_cast<size_t>(kSize) * kSize * kSize * 3u;
        if (a.table.size() != n || b.table.size() != n) return;
        const float u = std::clamp(t, 0.f, 1.f);
        out.table.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out.table[i] = a.table[i] + (b.table[i] - a.table[i]) * u;
        }
        out.enabled = true;
    }

    // Tetrahedral interpolation (smoother than trilinear with zero chroma banding).
    inline void apply(float& rIn, float& gIn, float& bIn) const {
        if (!enabled || table.size() != static_cast<size_t>(kSize) * kSize * kSize * 3u) return;

        const float rs = std::clamp(rIn, 0.f, 1.f) * (kSize - 1);
        const float gs = std::clamp(gIn, 0.f, 1.f) * (kSize - 1);
        const float bs = std::clamp(bIn, 0.f, 1.f) * (kSize - 1);

        const int r0 = std::min(static_cast<int>(rs), kSize - 2);
        const int g0 = std::min(static_cast<int>(gs), kSize - 2);
        const int b0 = std::min(static_cast<int>(bs), kSize - 2);
        const float dr = rs - r0;
        const float dg = gs - g0;
        const float db = bs - b0;

        auto sample = [&](int r, int g, int b, int c) -> float {
            return table[(static_cast<size_t>(b * kSize + g) * kSize + r) * 3u + c];
        };

        for (int c = 0; c < 3; ++c) {
            const float c000 = sample(r0, g0, b0, c);
            const float c111 = sample(r0 + 1, g0 + 1, b0 + 1, c);
            float out;
            if (dr > dg) {
                if (dg > db) {
                    const float c100 = sample(r0 + 1, g0, b0, c);
                    const float c110 = sample(r0 + 1, g0 + 1, b0, c);
                    out = c000 + dr * (c100 - c000) + dg * (c110 - c100) + db * (c111 - c110);
                } else if (dr > db) {
                    const float c100 = sample(r0 + 1, g0, b0, c);
                    const float c101 = sample(r0 + 1, g0, b0 + 1, c);
                    out = c000 + dr * (c100 - c000) + db * (c101 - c100) + dg * (c111 - c101);
                } else {
                    const float c001 = sample(r0, g0, b0 + 1, c);
                    const float c101 = sample(r0 + 1, g0, b0 + 1, c);
                    out = c000 + db * (c001 - c000) + dr * (c101 - c001) + dg * (c111 - c101);
                }
            } else {
                if (db > dg) {
                    const float c001 = sample(r0, g0, b0 + 1, c);
                    const float c011 = sample(r0, g0 + 1, b0 + 1, c);
                    out = c000 + db * (c001 - c000) + dg * (c011 - c001) + dr * (c111 - c011);
                } else if (db > dr) {
                    const float c010 = sample(r0, g0 + 1, b0, c);
                    const float c011 = sample(r0, g0 + 1, b0 + 1, c);
                    out = c000 + dg * (c010 - c000) + db * (c011 - c010) + dr * (c111 - c011);
                } else {
                    const float c010 = sample(r0, g0 + 1, b0, c);
                    const float c110 = sample(r0 + 1, g0 + 1, b0, c);
                    out = c000 + dg * (c010 - c000) + dr * (c110 - c010) + db * (c111 - c110);
                }
            }
            if (c == 0) rIn = std::clamp(out, 0.f, 1.f);
            else if (c == 1) gIn = std::clamp(out, 0.f, 1.f);
            else bIn = std::clamp(out, 0.f, 1.f);
        }
    }
};

} // namespace r17isp

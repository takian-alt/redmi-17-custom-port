#include "streaming_align_merge.h"

#include <algorithm>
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
constexpr int32_t kMaxTileWeight = 32; // 0..32 fixed-point temporal weight (ref frame = 32)
constexpr int32_t kWinMax = 32;        // 1D raised cosine quantized 0..32; 2D >> 5 -> 0..32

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

int32_t StreamingAlignMerge::sad16x16(const uint16_t* refLayer,
                                      const uint16_t* altLayer,
                                      int32_t lw, int32_t lh,
                                      int32_t rx, int32_t ry,
                                      int32_t ax, int32_t ay) {
    int32_t total = 0;
    const bool fastRef = (rx >= 0 && ry >= 0 && rx + 16 <= lw && ry + 16 <= lh);
    const bool fastAlt = (ax >= 0 && ay >= 0 && ax + 16 <= lw && ay + 16 <= lh);

    if (fastRef && fastAlt) {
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
        total = static_cast<int32_t>(vaddvq_u32(acc));
#else
        for (int32_t dy = 0; dy < 16; ++dy) {
            const uint16_t* rp = refLayer + static_cast<size_t>(ry + dy) * lw + rx;
            const uint16_t* ap = altLayer + static_cast<size_t>(ay + dy) * lw + ax;
            for (int32_t dx = 0; dx < 16; ++dx) {
                total += std::abs(static_cast<int32_t>(rp[dx]) - static_cast<int32_t>(ap[dx]));
            }
        }
#endif
        return total;
    }

    for (int32_t dy = 0; dy < 16; ++dy) {
        const int32_t rry = mirrorIndex(ry + dy, lh);
        const int32_t ary = mirrorIndex(ay + dy, lh);
        const uint16_t* rp = refLayer + static_cast<size_t>(rry) * lw;
        const uint16_t* ap = altLayer + static_cast<size_t>(ary) * lw;
        for (int32_t dx = 0; dx < 16; ++dx) {
            const int32_t rrx = mirrorIndex(rx + dx, lw);
            const int32_t arx = mirrorIndex(ax + dx, lw);
            total += std::abs(static_cast<int32_t>(rp[rrx]) - static_cast<int32_t>(ap[arx]));
        }
    }
    return total;
}

void StreamingAlignMerge::alignLayer(const uint16_t* refLayer,
                                     const uint16_t* altLayer,
                                     int32_t lw, int32_t lh,
                                     int32_t prevTx, int32_t prevTy,
                                     const Offset2i* prevOffsets,
                                     Offset2i* curOffsets,
                                     int32_t curTx, int32_t curTy,
                                     int32_t minPrevX, int32_t maxPrevX,
                                     int32_t minPrevY, int32_t maxPrevY) const {
    parallelForRows(0, curTy, numThreads_, [=](int32_t ty0, int32_t ty1) {
        for (int32_t ty = ty0; ty < ty1; ++ty) {
            const int32_t ry = ty * 8; // T_SIZE_2 / 2 = 8 in layer coordinates
            for (int32_t tx = 0; tx < curTx; ++tx) {
                const int32_t rx = tx * 8;
                int32_t baseOx = 0;
                int32_t baseOy = 0;
                if (prevOffsets != nullptr) {
                    const int32_t ptx = std::clamp(tx / 4, 0, prevTx - 1);
                    const int32_t pty = std::clamp(ty / 4, 0, prevTy - 1);
                    const Offset2i p = prevOffsets[pty * prevTx + ptx];
                    baseOx = 4 * std::clamp(p.x, minPrevX, maxPrevX);
                    baseOy = 4 * std::clamp(p.y, minPrevY, maxPrevY);
                }

                int32_t bestScore = INT32_MAX;
                int32_t bestDx = 0;
                int32_t bestDy = 0;
                for (int32_t dy = -4; dy <= 3; ++dy) {
                    for (int32_t dx = -4; dx <= 3; ++dx) {
                        const int32_t score = sad16x16(
                            refLayer, altLayer, lw, lh,
                            rx, ry,
                            rx + baseOx + dx, ry + baseOy + dy);
                        if (score < bestScore) {
                            bestScore = score;
                            bestDx = dx;
                            bestDy = dy;
                        }
                    }
                }
                curOffsets[ty * curTx + tx] = Offset2i{baseOx + bestDx, baseOy + bestDy};
            }
        }
    });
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
    accumNum_.assign(numPixels, 0u);
    const size_t numTiles = static_cast<size_t>(numTx_) * numTy_;
    tileWSum_.assign(numTiles, static_cast<uint32_t>(kMaxTileWeight));
    tileOffsets_.assign(numTiles, Offset2i{0, 0});
    tileWeights_.assign(numTiles, static_cast<uint32_t>(kMaxTileWeight));

    // Pre-allocate reusable alignment scratch buffers.
    const int32_t l1Tx = std::max(1, (numTx_ + 3) / 4);
    const int32_t l1Ty = std::max(1, (numTy_ + 3) / 4);
    const int32_t l2Tx = std::max(1, (l1Tx + 3) / 4);
    const int32_t l2Ty = std::max(1, (l1Ty + 3) / 4);
    alignL1_.resize(static_cast<size_t>(l1Tx) * l1Ty);
    alignL2_.resize(static_cast<size_t>(l2Tx) * l2Ty);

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
            uint32_t* ap = accumNum_.data() + static_cast<size_t>(y) * w_;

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
                ap[x] = static_cast<uint32_t>(rp[x]) * wSum;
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
                                     int32_t pixelStrideBytes) {
    if (!initialized_ || !rawBytes) return false;

    const auto tStart = std::chrono::steady_clock::now();

    // Zero-copy path if camera ImageReader direct buffer is tightly packed uint16.
    const uint16_t* altPtr = nullptr;
    if (pixelStrideBytes == 2 && rowStrideBytes == w_ * 2) {
        altPtr = reinterpret_cast<const uint16_t*>(rawBytes);
    } else {
        unpackFrame(rawBytes, rowStrideBytes, pixelStrideBytes, altScratch_);
        altPtr = altScratch_.data();
    }

    buildPyramid(altPtr, altPyr_);

    const int32_t l1Tx = std::max(1, (numTx_ + 3) / 4);
    const int32_t l1Ty = std::max(1, (numTy_ + 3) / 4);
    const int32_t l2Tx = std::max(1, (l1Tx + 3) / 4);
    const int32_t l2Ty = std::max(1, (l1Ty + 3) / 4);

    // Coarse-to-fine hierarchical alignment matching hdr-plus/src/align.cpp.
    alignLayer(refPyr_.l2.data(), altPyr_.l2.data(), refPyr_.w2, refPyr_.h2,
               0, 0, nullptr, alignL2_.data(), l2Tx, l2Ty, 0, 0, 0, 0);

    alignLayer(refPyr_.l1.data(), altPyr_.l1.data(), refPyr_.w1, refPyr_.h1,
               l2Tx, l2Ty, alignL2_.data(), alignL1_.data(), l1Tx, l1Ty,
               -4, 3, -4, 3);

    alignLayer(refPyr_.l0.data(), altPyr_.l0.data(), refPyr_.w0, refPyr_.h0,
               l1Tx, l1Ty, alignL1_.data(), tileOffsets_.data(), numTx_, numTy_,
               -20, 15, -20, 15);

    const auto tAligned = std::chrono::steady_clock::now();
    stats_.alignMs += std::chrono::duration<double, std::milli>(tAligned - tStart).count();

    // Compute temporal robustness weights per tile (reject motion/ghosting).
    int64_t acceptedTiles = 0;
    double frameWeightSum = 0.0;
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
                const int32_t sad = sad16x16(
                    refPyr_.l0.data(), altPyr_.l0.data(),
                    refPyr_.w0, refPyr_.h0,
                    rx, ry, rx + l0Off.x, ry + l0Off.y);
                const float meanL1 = (static_cast<float>(sad) / 256.f) * scaleTo16_;

                uint32_t tw = 0;
                if (meanL1 <= maxDist) {
                    const float normDist = std::max(1.f, (meanL1 - minDist) / std::max(1.f, factor) + 1.f);
                    const float wFloat = 1.f / normDist;
                    tw = static_cast<uint32_t>(std::clamp(std::lround(wFloat * kMaxTileWeight),
                                                          0L, static_cast<long>(kMaxTileWeight)));
                }
                tileWeights_[tIdx] = tw;
                tileWSum_[tIdx] += tw;
                // Convert l0 offset to full-res EVEN Bayer offset to preserve CFA phase!
                tileOffsets_[tIdx] = Offset2i{l0Off.x * 2, l0Off.y * 2};
            }
        }
    });

    for (size_t i = 0; i < tileWeights_.size(); ++i) {
        if (tileWeights_[i] > 0) ++acceptedTiles;
        frameWeightSum += static_cast<double>(tileWeights_[i]) / kMaxTileWeight;
    }

    // Reject entire frame only if virtually every tile failed alignment.
    if (acceptedTiles < static_cast<int64_t>(tileWeights_.size()) / 8) {
        for (size_t i = 0; i < tileWeights_.size(); ++i) {
            tileWSum_[i] -= tileWeights_[i];
        }
        ++stats_.framesRejected;
        return true;
    }

    totalWeightAccum_ += frameWeightSum;
    totalTileCount_ += static_cast<int64_t>(tileWeights_.size());
    ++stats_.framesAccepted;

    // Accumulate weighted, raised-cosine-blended pixels directly into accumNum_.
    parallelForRows(0, h_, numThreads_, [this, altPtr](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t t0y = std::clamp(y / kTileStep - 1, 0, numTy_ - 1);
            const int32_t t1y = std::clamp(y / kTileStep, 0, numTy_ - 1);
            const int32_t iy0 = y - t0y * kTileStep;
            const int32_t iy1 = y - t1y * kTileStep;
            const uint32_t wy0 = (iy0 >= 0 && iy0 < kTileSize) ? winLut_[iy0] : 0;
            const uint32_t wy1 = (iy1 >= 0 && iy1 < kTileSize) ? winLut_[iy1] : 0;

            uint32_t* ap = accumNum_.data() + static_cast<size_t>(y) * w_;

            for (int32_t x = 0; x < w_; ++x) {
                const int32_t t0x = std::clamp(x / kTileStep - 1, 0, numTx_ - 1);
                const int32_t t1x = std::clamp(x / kTileStep, 0, numTx_ - 1);
                const int32_t ix0 = x - t0x * kTileStep;
                const int32_t ix1 = x - t1x * kTileStep;
                const uint32_t wx0 = (ix0 >= 0 && ix0 < kTileSize) ? winLut_[ix0] : 0;
                const uint32_t wx1 = (ix1 >= 0 && ix1 < kTileSize) ? winLut_[ix1] : 0;

                const size_t i00 = static_cast<size_t>(t0y) * numTx_ + t0x;
                const size_t i10 = static_cast<size_t>(t0y) * numTx_ + t1x;
                const size_t i01 = static_cast<size_t>(t1y) * numTx_ + t0x;
                const size_t i11 = static_cast<size_t>(t1y) * numTx_ + t1x;

                uint32_t addVal = 0;

                const uint32_t tw00 = tileWeights_[i00];
                if (tw00 > 0) {
                    const uint32_t c = (wx0 * wy0) >> 5;
                    const Offset2i o = tileOffsets_[i00];
                    const int32_t ax = std::clamp(x + o.x, 0, w_ - 1);
                    const int32_t ay = std::clamp(y + o.y, 0, h_ - 1);
                    // Preserve Bayer parity if clamped at edge.
                    const int32_t pax = ((ax ^ x) & 1) ? ((ax > 0) ? ax - 1 : ax + 1) : ax;
                    const int32_t pay = ((ay ^ y) & 1) ? ((ay > 0) ? ay - 1 : ay + 1) : ay;
                    addVal += static_cast<uint32_t>(altPtr[static_cast<size_t>(pay) * w_ + pax]) * (c * tw00);
                }

                if (t1x != t0x) {
                    const uint32_t tw10 = tileWeights_[i10];
                    if (tw10 > 0) {
                        const uint32_t c = (wx1 * wy0) >> 5;
                        const Offset2i o = tileOffsets_[i10];
                        const int32_t ax = std::clamp(x + o.x, 0, w_ - 1);
                        const int32_t ay = std::clamp(y + o.y, 0, h_ - 1);
                        const int32_t pax = ((ax ^ x) & 1) ? ((ax > 0) ? ax - 1 : ax + 1) : ax;
                        const int32_t pay = ((ay ^ y) & 1) ? ((ay > 0) ? ay - 1 : ay + 1) : ay;
                        addVal += static_cast<uint32_t>(altPtr[static_cast<size_t>(pay) * w_ + pax]) * (c * tw10);
                    }
                }

                if (t1y != t0y) {
                    const uint32_t tw01 = tileWeights_[i01];
                    if (tw01 > 0) {
                        const uint32_t c = (wx0 * wy1) >> 5;
                        const Offset2i o = tileOffsets_[i01];
                        const int32_t ax = std::clamp(x + o.x, 0, w_ - 1);
                        const int32_t ay = std::clamp(y + o.y, 0, h_ - 1);
                        const int32_t pax = ((ax ^ x) & 1) ? ((ax > 0) ? ax - 1 : ax + 1) : ax;
                        const int32_t pay = ((ay ^ y) & 1) ? ((ay > 0) ? ay - 1 : ay + 1) : ay;
                        addVal += static_cast<uint32_t>(altPtr[static_cast<size_t>(pay) * w_ + pax]) * (c * tw01);
                    }
                }

                if (t1x != t0x && t1y != t0y) {
                    const uint32_t tw11 = tileWeights_[i11];
                    if (tw11 > 0) {
                        const uint32_t c = (wx1 * wy1) >> 5;
                        const Offset2i o = tileOffsets_[i11];
                        const int32_t ax = std::clamp(x + o.x, 0, w_ - 1);
                        const int32_t ay = std::clamp(y + o.y, 0, h_ - 1);
                        const int32_t pax = ((ax ^ x) & 1) ? ((ax > 0) ? ax - 1 : ax + 1) : ax;
                        const int32_t pay = ((ay ^ y) & 1) ? ((ay > 0) ? ay - 1 : ay + 1) : ay;
                        addVal += static_cast<uint32_t>(altPtr[static_cast<size_t>(pay) * w_ + pax]) * (c * tw11);
                    }
                }

                ap[x] += addVal;
            }
        }
    });

    const auto tMerged = std::chrono::steady_clock::now();
    stats_.mergeMs += std::chrono::duration<double, std::milli>(tMerged - tAligned).count();
    stats_.peakRssKb = std::max(stats_.peakRssKb, getCurrentPeakRssKb());
    return true;
}

std::vector<uint16_t> StreamingAlignMerge::finalize() {
    if (!initialized_) return {};

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint16_t> merged(static_cast<size_t>(w_) * h_);

    parallelForRows(0, h_, numThreads_, [this, &merged](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t t0y = std::clamp(y / kTileStep - 1, 0, numTy_ - 1);
            const int32_t t1y = std::clamp(y / kTileStep, 0, numTy_ - 1);
            const int32_t iy0 = y - t0y * kTileStep;
            const int32_t iy1 = y - t1y * kTileStep;
            const uint32_t wy0 = (iy0 >= 0 && iy0 < kTileSize) ? winLut_[iy0] : 0;
            const uint32_t wy1 = (iy1 >= 0 && iy1 < kTileSize) ? winLut_[iy1] : 0;

            const uint32_t* ap = accumNum_.data() + static_cast<size_t>(y) * w_;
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
                    const uint32_t val = (ap[x] + (den >> 1)) / den;
                    out[x] = static_cast<uint16_t>(std::min<uint32_t>(val, 65535u));
                }
            }
        }
    });

    if (totalTileCount_ > 0) {
        stats_.avgTileWeight = static_cast<float>(totalWeightAccum_ / static_cast<double>(totalTileCount_));
    }

    // Immediately release pyramid & accumulator memory before finish stage allocates strips!
    std::vector<uint16_t>().swap(ref_);
    std::vector<uint16_t>().swap(refPyr_.l0);
    std::vector<uint16_t>().swap(refPyr_.l1);
    std::vector<uint16_t>().swap(refPyr_.l2);
    std::vector<uint16_t>().swap(altPyr_.l0);
    std::vector<uint16_t>().swap(altPyr_.l1);
    std::vector<uint16_t>().swap(altPyr_.l2);
    std::vector<uint16_t>().swap(altScratch_);
    std::vector<uint32_t>().swap(accumNum_);
    std::vector<uint32_t>().swap(tileWSum_);
    std::vector<uint32_t>().swap(tileWeights_);
    std::vector<Offset2i>().swap(alignL1_);
    std::vector<Offset2i>().swap(alignL2_);
    initialized_ = false;

    const auto t1 = std::chrono::steady_clock::now();
    stats_.mergeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_.peakRssKb = std::max(stats_.peakRssKb, getCurrentPeakRssKb());
    return merged;
}

} // namespace r17isp

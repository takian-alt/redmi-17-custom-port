#pragma once

#include "isp_types.h"

#include <cstdint>

namespace r17isp {

/**
 * Strip-based finishing ISP fixing all upstream hdr-plus finish.cpp bugs:
 *  1. Dynamic per-site black/white level & CFA handling (RGGB/GRBG/GBRG/BGGR) with safe mirroring.
 *  2. Malvar-He-Cutler 5x5 demosaic.
 *  3. Edge-preserving YUV chroma bilateral denoising (actually wired in!).
 *  4. Camera-to-linear-sRGB CCM & profile-tuned white balance bias.
 *  5. Global 8x-downsampled multi-scale local tone mapping (shadow lift / highlight roll-off,
 *     zero strip seams, < 2 MiB working buffer).
 *  6. Profile-tuned S-curve contrast, subtle warm skin tone shift (iPhone), saturation, and sRGB gamma.
 *  7. Halo-clamped Y-channel DoG unsharp masking (actually wired in!).
 *  8. Optional 4x-downsampled Ultra HDR gain map (log2 residual encoded into uint8).
 *
 * Peak working memory during finish: ~7.5 MiB strip buffers + 2 MiB tone map grid!
 */
bool runFinishIsp(const uint16_t* mergedBayer,
                  const FrameMetadata& meta,
                  ColorProfile profile,
                  CaptureMode mode,
                  uint8_t* outRgbInterleaved,
                  uint8_t* outGainmapOrNull,
                  int32_t gainmapWidth,
                  int32_t gainmapHeight,
                  BurstStats& stats);

} // namespace r17isp

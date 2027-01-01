#pragma once

#include "isp_types.h"
#include "lut3d.h"

#include <cstdint>

namespace r17isp {

/**
 * v0.3.0 Hardware-Calibrated Strip Finishing ISP:
 *  1. Per-site black/white normalization + 3x3 same-color hot-pixel outlier suppression.
 *  2. Linear Bayer Lens Shading Correction (LSC) using Camera2 STATISTICS_LENS_SHADING_CORRECTION_MAP.
 *  3. White balance (camera AWB gains x profile bias).
 *  4. RCD (Ratio Corrected Demosaicing) — edge-directed green + color-difference interpolation.
 *  5. Calibrated ForwardMatrix/CCM -> linear sRGB, neutral-anchor AWB guard, black anchor,
 *     local tone mapping, filmic highlight desaturation roll-off, sRGB gamma, S-curve contrast.
 *  6. Perceptual YUV chroma bilateral + noise-model-driven 5x5 edge-aware luma denoise
 *     (optionally accelerated by Mali-G52 Vulkan 1.3 compute shader with seamless CPU fallback!).
 *  7. YCbCr skin-tone protection, selective vibrance/saturation, 2-band clarity + halo-clamped sharpen.
 *  8. Optional 17x17x17 tetrahedral 3D Color LUT hook (ready for v0.4 paired ML color matching).
 */
bool runFinishIsp(const uint16_t* mergedBayer,
                  const FrameMetadata& meta,
                  ColorProfile profile,
                  CaptureMode mode,
                  uint8_t* outRgbInterleaved,
                  uint8_t* outGainmapOrNull,
                  int32_t gainmapWidth,
                  int32_t gainmapHeight,
                  BurstStats& stats,
                  const Lut3D* lutOrNull = nullptr);

} // namespace r17isp

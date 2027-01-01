# Redmi17Cam v0.3.0 — Hardware-Calibrated ISP & Mali-G52 GPU Design

## 1. Intent & Why

Redmi17Cam `v0.2.1` already outperforms the user's previous reference edits (`OPTIK_EDIT`) indoors on sharpness (`EdgeStd 22.87`), highlight headroom (`p95 = 179`), dynamic range (`0.00%` crushed blacks vs `OPTIK`'s `2.8–4.6%`), and white balance (`HiRGB = (196, 195, 188)`). However, the real target is **getting as close as physically possible to real Google Pixel and iPhone photo quality** by exploiting the **exact Redmi 17 (`2606FRN72Y` / `leedsa`) hardware** rather than building a generic camera app.

Three major hardware capabilities remain untapped in `v0.2.1`:
1. **Per-frame sensor & optics calibration** (`LENS_SHADING_MAP`, `SENSOR_NOISE_PROFILE`, `FORWARD_MATRIX1/2`, `HOT_PIXEL_MODE`, vendor 50 MP / remosaic stream check).
2. **True flagship computational fusion & demosaicing** (replacing spatial L1 tile averaging with **noise-model-driven 2D Wiener frequency-domain merge**, upgrading Malvar `5×5` to **RCD edge-directed demosaicing**, and adding **edge-aware flat-wall luma denoising** to eliminate the slight grain left on smooth walls).
3. **ARM Mali-G52 GPU acceleration** via **Vulkan 1.3.278** compute shaders (offloading parallel pixel-heavy finishing stages so processing is faster and larger bursts stay responsive).

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Eliminate corner vignetting & color shading** (green/magenta tint shifts toward frame edges) by applying Camera2's dynamic `STATISTICS_LENS_SHADING_CORRECTION_MAP` in linear Bayer space before WB/demosaic.
- **Cut smooth-wall grain without softening fine detail** (net mesh, hair, foliage, text) by driving both frequency-domain merge weights and perceptual luma denoising from Camera2's actual `SENSOR_NOISE_PROFILE` (`S`, `O` shot/read noise coefficients for the captured burst frame).
- **Fix burst frame-0 metadata pairing**: match the burst's actual `TotalCaptureResult` (by `SENSOR_TIMESTAMP`, bounded 250 ms wait with fallback to `latestPreviewResult`) instead of reading stale preview ISO/noise coefficients (critical in Night mode where shutter/ISO jump dramatically!).
- **Sharper, artifact-free detail** by replacing Malvar `5×5` with **RCD (Ratio Corrected Demosaicing)** (dramatically lower zippering/moiré on fabrics, mosquito nets, and brick walls).
- **Calibrated Camera→XYZ→sRGB color science** using `SENSOR_FORWARD_MATRIX1/2` + CCT interpolation when available (falling back cleanly to `COLOR_CORRECTION_TRANSFORM`).
- **GPU-accelerated finish path** on the **Mali-G52 (Vulkan 1.3)** with automatic, **perceptually equivalent** (`±1–2` LSB vs CPU FP32) **CPU NEON fallback** if Vulkan initialization fails or runs low on memory.
- **Clean plug-in slot for future `v0.4` Paired ML Color Matching**: optional `17×17×17` tetrahedral **3D Color LUT** stage at the end of the RGB output pass (identity/disabled by default in `v0.3.0`).
- **One-tap in-app Hardware Diagnostics export** (dumps full `CameraCharacteristics`, `TotalCaptureResult`, vendor tags, `LENS_SHADING_MAP` size, `SENSOR_NOISE_PROFILE`, and `MAXIMUM_RESOLUTION` 50 MP availability to `DCIM/Redmi17Cam/` or `Downloads/Redmi17Cam/`) so calibration tuning never requires PC `adb`.

### Non-Goals (`v0.3.0`)
- Training or shipping an end-to-end neural ISP / UNet / transformer model.
- Video recording, portrait depth blur, or UI redesign.
- Changing the `Pixel` / `iPhone` switchable look controls or removing optional merged DNG / Ultra HDR saving.

### Anti-Goals (Failure Conditions Even If Code Compiles)
- **ISP-internal peak native memory exceeding `160 MiB`** (or host 10-frame `4096 × 3072` benchmark `VmHWM` exceeding `240 MiB` including harness input/output buffers) — note `PhotoProcessor` MUST run `finalize()` (releasing `ref_`/`accumNum_`) **before** allocating `outRgb` (`36 MiB`).
- **Baking single-frame denoising into exported linear DNGs** (merged DNG must stay clean linear multi-frame merged Bayer data so `SENSOR_NOISE_PROFILE` remains honest).
- **Reintroducing `v0.1.0`-style blocky tile artifacts, edge smears, or washed-out milky blacks.**
- **Exceeding the host latency budget** (`total ≤ 12 s` for 10-frame 4K Release) or degrading silently on Mali-G52 r49p1 Vulkan quirks.
- **Breaking front-camera `BGGR` edge safety or natural skin tones.**

## 3. Target Hardware Constraints (`leedsa`)

| Constraint | Value | Design Rule |
|---|---|---|
| **Device / OS** | Redmi 17 (`2606FRN72Y`, `leedsa`), Android 17 (API 37), HyperOS 4.0, non-root, locked bootloader | Pure Camera2 NDK/Java APIs; no root/vendor-lib hacks |
| **CPU** | MediaTek Helio G91-Ultra (`MT6769K`, `2× A75 @ 2.0 GHz + 6× A55 @ 1.8 GHz`, `arm64-v8a`) | Cap CPU workers at 4 threads; use ARM NEON where applicable |
| **GPU** | ARM Mali-G52 (Bifrost 7.4, 2 shader cores, 256 KB L2), **Vulkan 1.3.278**, GLES 3.2 | Small `64`-row strip SSBOs (`≤ 9 MiB` total ping-pong); FP16 ALU allowed for `±1–2` LSB perceptual parity |
| **RAM** | 4.0 GB physical (~804 MB free idle) | Hard ceiling: **≤ 160 MiB ISP-internal native memory**; allocate `outRgb` *after* `finalize()` frees burst buffers |
| **Back Camera (ID 0)** | `4096 × 3072` (`12.6 MP`), `RGGB`, `f/1.8`, `LEVEL_3`, `RAW_SENSOR`, no OIS, AF/Macro | 24 MiB/frame RAW; global motion prior + frequency merge |
| **Front Camera (ID 1)** | `3264 × 2448` (`8.0 MP`), `BGGR`, `f/2.05`, `LEVEL_3`, `RAW_SENSOR`, no OIS, fixed focus | Dynamic CFA everywhere; selfie-safe skin/sharpness tuning |
| **Display** | 6.90" `1600 × 720`, 120 Hz, SDR sRGB only | Output must look punchy in SDR sRGB (Ultra HDR stays optional) |

## 4. Approaches Considered

| Approach | Summary | Trade-off | Status |
|---|---|---|---|
| **A. Hardware-Calibrated ISP + Vulkan 1.3 GPU** | Dynamic Camera2 calibration (`LSC`, `NoiseModel`, `ForwardMatrix`), burst timestamp metadata pairing, 2D frequency-domain Wiener merge, RCD demosaic, noise-driven luma denoise, Mali-G52 Vulkan compute finish (with CPU fallback), and ready `17×17×17` 3D LUT hook + diagnostics exporter. | Biggest real-world gain in sharpness, noise cleanliness, corner color, and speed with zero dataset needed. Manual tone/color style still used until LUT is trained. | **Picked (by user)** |
| **B. Paired ML Color Matching (Tiny 3D LUT)** | Capture 30–60 paired Redmi 17 → real iPhone/Pixel target shots, train a ~58 KB `17×17×17` LUT offline, apply in `< 5 ms`. | Locks color mood/skin/contrast closer to target device, but cannot fix demosaic artifacts or noise alone; requires paired same-scene dataset. | Deferred to `v0.4` (hook built now!) |
| **C. End-to-End Neural ISP (UNet / TFLite)** | Neural net maps RAW bursts straight to flagship RGB. | Needs 500–2,000+ aligned RAW↔iPhone pairs and a flagship NPU. Helio G91-Ultra lacks a flagship NPU and would hit 15–40+ s latency / OOM kills. | Rejected for `leedsa` |

## 5. Technical Design (Builder-Check Decisions Applied)

### 5.1 Calibration Metadata, Burst Pairing & Diagnostics (`camera/`)
- **Timestamp-matched burst metadata *(builder call)*:** On shutter press, store incoming `TotalCaptureResult`s in a small timestamp-keyed map. For burst frame `0`, wait briefly (bounded `≤ 250 ms`) for the matching `SENSOR_TIMESTAMP` result before calling `NativeIspBridge.beginBurst(...)` (keeping `Image` closed promptly only after forwarding; falls back to `latestPreviewResult` only if timeout occurs). This ensures Night mode (`CONTROL_AE_MODE_OFF`) receives the **actual** ISO, exposure time, `SENSOR_NOISE_PROFILE`, and `LENS_SHADING_CORRECTION_MAP`.
- **Standard Camera2 `SENSOR_NOISE_PROFILE` semantics *(builder call — fixed from draft)*:** Android Camera2 specifies `SENSOR_NOISE_PROFILE` `[S, O]` are **already normalized to `[0..1]` linear space including the frame's current gain** — do **NOT** double-multiply by `analogGain × digitalGain`!
  - Clamp/validate sanity (fallback to ISO-scaled empirical `[S, O]` if the HAL omits the tag or reports all zeros).
  - Propagate linear variance into perceptual sRGB space via the local gain + sRGB curve derivative approximation: `σ_y(Y) ≈ sqrt(max(O, S * Y_lin + O)) * localGain * d(sRGB)/d(lin)` so flat-wall denoising scales truthfully with exposure and shadows.
- **Other calibration fields captured per burst:**
  - `STATISTICS_LENS_SHADING_CORRECTION_MAP` (`rows × cols × 4` float gains in Bayer `R, G0, G1, B` order; request `STATISTICS_LENS_SHADING_MAP_MODE_ON`).
  - `SENSOR_FORWARD_MATRIX1/2`, `SENSOR_COLOR_TRANSFORM1/2`, `SENSOR_REFERENCE_ILLUMINANT1/2` (interpolated by CCT estimated from `COLOR_CORRECTION_GAINS`, falling back to `COLOR_CORRECTION_TRANSFORM`).
  - Lightweight **3×3 Bayer same-color hot-pixel outlier suppressor** in native ISP using the noise model (`> 4σ` spike replaced by median of same-color neighbors).
- **1-tap Diagnostics Exporter** in Settings sheet: saves `diagnostics_<timestamp>.txt` with full `CameraCharacteristics` (ID 0 & ID 1), `MAXIMUM_RESOLUTION` 50 MP availability check, vendor tags, `LENS_SHADING_MAP` grid dimensions/sample, `SENSOR_NOISE_PROFILE`, and latest `TotalCaptureResult`.

### 5.2 Streaming Alignment + Frequency-Domain Wiener Merge (`cpp/streaming_align_merge.*`)
- **Keep `v0.2.1`'s proven global coarse-to-fine motion prior + `±2 px` `l0` constrained refinement + `3×3` median outlier filter** (guarantees zero macro-block jumps on smooth walls and repeating nets).
- **Upgrade merge to `8×8` orthonormal 2D DCT per CFA plane (`16×16` full-res tile, half-overlapped!) Wiener shrinkage merge:**
  - Inside `accumulate()`, transform both aligned `ref` and `alt` `8×8` same-color blocks to 2D DCT coefficients (`< 4 KB` thread-local stack scratch — **zero extra full-frame RAM!**).
  - Compute noise variance `σ² = S * mean_tile_luma + O` from `SENSOR_NOISE_PROFILE` (converted to tile coefficient energy).
  - Wiener weight per frequency `(u, v)`: `w(u, v) = d² / (d² + c * σ²)` where `d = ref_coeff - alt_coeff`, `c = 1.0` (HDR+) or `1.4` (Night).
  - Blended tile `merged_coeff = (1 - w) * alt_coeff + w * ref_coeff`, inverse-DCT, and raised-cosine accumulate into **`accumNum_` (`48 MiB`) + `tileWSum_` (`0.2 MiB`)**.
- **Single-frame `ref` denoising kept OUT of exported DNGs *(builder call)*:** `StreamingAlignMerge` performs **multi-frame fusion only** — no single-frame `ref` shrinkage is baked into the merged Bayer buffer, keeping optional **merged 16-bit DNG** output faithful to linear sensor physics. Single-frame residual noise cleanup happens cleanly inside `finish_isp`!

### 5.3 Hardware-Calibrated Finish ISP (`cpp/finish_isp.*`)
Exact stage order (kept **identical** between CPU NEON and Vulkan paths!), in overlapping `64`-row strips (`+12`-row halo):
1. **Per-site Black/White Normalization** + **Hot-Pixel Outlier Suppression**.
2. **Lens Shading Correction (LSC):** Bilinearly upsample `R, G0, G1, B` `LENS_SHADING_MAP` gain grid in linear Bayer space before WB.
3. **White Balance** (camera AWB gains × calibrated profile bias).
4. **RCD (Ratio Corrected Demosaicing)** (replaces Malvar `5×5`, safe mirrored edges for `RGGB` & `BGGR`).
5. **Calibrated Color Transform (`ForwardMatrix` / `CCM`)** → linear sRGB.
6. **Neutral-Patch AWB Guard** (`±7%` max), **Percentile Black-Point Anchor**, **Local Tone Mapping Gain Map** (8× grid), **Filmic Highlight Desaturation Roll-Off**, **sRGB Gamma**, and **Global S-Curve Contrast** *(runs BEFORE perceptual YUV denoise, matching `v0.2.1`!)*.
7. **Perceptual sRGB YUV Space**:
   - **Edge-preserving Chroma Bilateral Denoise** (1 pass HDR+, 2 passes Night).
   - **Noise-Model-Driven Edge-Aware Luma Denoise (`5×5` bilateral)** scaled by propagated `σ_y(Y)` (smooths flat indoor walls dramatically while preserving crisp mesh/hair/eye edges!).
   - **YCbCr Skin-Tone Protection** + **Selective Vibrance / Saturation** + **2-Band Clarity & Halo-Clamped Y Sharpening**.
8. **Optional `17×17×17` Tetrahedral 3D Color LUT Hook** (`cpp/lut3d.h`): final RGB pass, identity/disabled by default in `v0.3.0`, ready for `v0.4` paired ML LUT weights (`~58 KB`, `< 5 ms`).

### 5.4 Mali-G52 Vulkan 1.3 Compute Backend (`cpp/vulkan_finish.*`)
- **Dynamic `dlopen("libvulkan.so")`** loader (zero link failures on non-Vulkan environments / Linux host tests).
- **Exact parity rules *(builder call)*:**
  - **Precision:** Perceptual parity (`±1–2` LSB max diff vs CPU FP32 reference), allowing `mediump` / FP16 ALU inside shaders where safe on Mali-G52.
  - **Stage order:** Matches §5.3 stages 7–8 **exactly** (contrast already applied before Vulkan YUV pass; optional 3D LUT at the end!).
  - **Memory-safe staging *(builder call — fixed from draft)*:** Process **`64`-row strips (+12-row halo = `88` rows)**. One `rgba16f` strip at `4096 × 88` is **`2.8 MiB`** — ping-pong input + intermediate + output stays **`≤ 8.5 MiB` total**, strictly under `12 MiB`!
- Precompiled SPIR-V (`glslc` from NDK `27.3.13750724`) checked in as `const uint32_t[]` headers (zero runtime shader compiler bloat).
- **Settings toggle:** `GPU Acceleration (Vulkan)` (default **On** when supported); automatic seamless CPU fallback on any Vulkan init/dispatch error. Debug stats overlay reports `backend=vulkan|cpu`.

### 5.5 Verification & Memory Accounting
- **Buffer lifetime tightening (`PhotoProcessor.kt` / `jni_bridge.cpp`):** Split native finalize (`finalizeMerge()` releases `ref_`/`accumNum_`) from `finish()`, **or** allocate `outRgb` inside `finish` *after* `finalize()` returns so Android whole-app native peak stays strictly under **`180 MiB`**.
- **Host Unit Tests (`ctest` under ASan + UBSan):**
  - Keep all 8 existing tests passing.
  - **Add 5 new tests:**
    1. `testLensShadingCorrection`: synthetic vignetted (`0.5×`) + color-tinted corners with matching `2×2` LSC map → verifies uniform brightness & zero tint shift.
    2. `testWienerMergeDetailPreservation`: noisy textured image with sharp edges → verifies `≥ 6×` flat noise variance reduction AND higher edge retention than spatial averaging.
    3. `testRcdDemosaicAntiZipper`: high-frequency vertical stripes on `RGGB` and `BGGR` → verifies reduced false color/zippering vs Malvar `5×5`.
    4. `testFlatWallLumaDenoise`: dim noisy flat wall + crisp dark edge → verifies wall noise drops `≥ 40%` while edge gradient stays `≥ 92%`.
    5. `testLut3dIdentityAndTransform`: identity `17×17×17` LUT within `≤ 1` LSB; warm test LUT shifts R−B cleanly.
- **Host 10-frame `4096 × 3072` Release benchmark:**
  - Verify `total ≤ 12 s` (baseline `v0.2.1` was `~9.6 s`: `2.56s` align + `1.68s` merge + `5.35s` finish).
  - Verify **ISP-internal native memory `≤ 160 MiB`** and **harness `VmHWM ≤ 240 MiB`**.
- **Android Build & Release:** `./gradlew :app:assembleDebug --no-daemon` + GitHub Actions `v0.3.0` release.

## 6. Left to the Builder
- Exact SPIR-V compilation helper script using NDK `27.3.13750724`'s `glslc`.
- Exact CCT estimation table when interpolating `ForwardMatrix1/2` (standard D65 / A / D50 fallback).
- Minor layout of the **Export Camera Diagnostics** button and **Vulkan GPU** toggle in the existing Settings bottom sheet.
- Exact `c` Wiener shrinkage constant tuning within `[0.8, 1.8]` to pass `testWienerMergeDetailPreservation`.

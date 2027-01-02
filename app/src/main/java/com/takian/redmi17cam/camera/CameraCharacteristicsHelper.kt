package com.takian.redmi17cam.camera

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.LensShadingMap
import android.os.Build
import android.util.Range
import android.util.Rational
import android.util.Size
import java.util.Locale
import kotlin.math.abs

object CameraCharacteristicsHelper {

    // Bradford-adapted D50 XYZ -> linear sRGB matrix.
    private val XYZ_D50_TO_SRGB = floatArrayOf(
         3.1338561f, -1.6168667f, -0.4906146f,
        -0.9787684f,  1.9161415f,  0.0334540f,
         0.0719453f, -0.2289914f,  1.4052427f,
    )

    fun discoverCameras(cameraManager: CameraManager): List<CameraDeviceProfile> {
        val result = mutableListOf<CameraDeviceProfile>()
        for (id in cameraManager.cameraIdList) {
            val chars = cameraManager.getCameraCharacteristics(id)
            val facing = chars.get(CameraCharacteristics.LENS_FACING) ?: continue
            if (facing != CameraCharacteristics.LENS_FACING_BACK &&
                facing != CameraCharacteristics.LENS_FACING_FRONT
            ) {
                continue
            }
            val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: continue
            if (!caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW)) continue

            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: continue
            val rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR) ?: continue
            if (rawSizes.isEmpty()) continue
            val largestRaw = rawSizes.maxByOrNull { it.width.toLong() * it.height.toLong() } ?: continue

            val previewSizes = map.getOutputSizes(SurfaceTexture::class.java).orEmpty()
            val targetRatio = largestRaw.width.toFloat() / largestRaw.height.toFloat()
            val previewSize = previewSizes
                .filter { it.width <= 1920 && it.height <= 1440 }
                .minByOrNull { size ->
                    val r = size.width.toFloat() / size.height.toFloat()
                    abs(r - targetRatio) * 1000f + abs(size.width - 1440) * 0.01f
                } ?: Size(1280, 960)

            val cfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
                ?: CameraMetadata.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB
            val cfaName = when (cfa) {
                CameraMetadata.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB -> "RGGB"
                CameraMetadata.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> "GRBG"
                CameraMetadata.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> "GBRG"
                CameraMetadata.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> "BGGR"
                else -> "RGGB"
            }

            val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)
            val hasAutoFocus = afModes.contains(CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE) ||
                afModes.contains(CameraMetadata.CONTROL_AF_MODE_AUTO)
            val hasMacroFocus = afModes.contains(CameraMetadata.CONTROL_AF_MODE_MACRO)

            val faceModes = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES)
                ?: IntArray(0)
            val faceDetectMode = when {
                faceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE) ->
                    CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE
                faceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL) ->
                    CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL
                else -> CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
            }

            val lscModes = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES)
                ?: IntArray(0)
            val supportsLscMap = lscModes.contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON)

            val supportsZsl = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && (
                chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                    ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_PRIVATE_REPROCESSING) == true ||
                    chars.keys.any { it.name == "com.mediatek.control.capture.available.zsl.modes" }
                )

            val blackPattern = chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            val staticBlack = FloatArray(4) { 64f }
            if (blackPattern != null) {
                staticBlack[0] = blackPattern.getOffsetForIndex(0, 0).toFloat()
                staticBlack[1] = blackPattern.getOffsetForIndex(1, 0).toFloat()
                staticBlack[2] = blackPattern.getOffsetForIndex(0, 1).toFloat()
                staticBlack[3] = blackPattern.getOffsetForIndex(1, 1).toFloat()
            }

            val whiteLevel = (chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023).toFloat()
            val activeArray = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                ?: Rect(0, 0, largestRaw.width, largestRaw.height)
            val maxDigitalZoom = (chars.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 4.0f)
                .coerceIn(1.0f, 8.0f)
            val aeCompRange = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: Range(0, 0)
            val aeCompStep = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP) ?: Rational(1, 6)
            val focalLengths = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            val apertures = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)

            result += CameraDeviceProfile(
                cameraId = id,
                isFront = (facing == CameraCharacteristics.LENS_FACING_FRONT),
                rawSize = largestRaw,
                previewSize = previewSize,
                activeArray = activeArray,
                cfaPattern = cfa,
                cfaName = cfaName,
                sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION)
                    ?: if (facing == CameraCharacteristics.LENS_FACING_FRONT) 270 else 90,
                hasFlash = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true,
                hasAutoFocus = hasAutoFocus,
                hasMacroFocus = hasMacroFocus,
                supportsLscMap = supportsLscMap,
                supportsZsl = supportsZsl,
                maxAfRegions = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0,
                maxAeRegions = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0,
                faceDetectMode = faceDetectMode,
                maxDigitalZoom = maxDigitalZoom,
                aeCompRange = aeCompRange,
                aeCompStep = aeCompStep,
                exposureRangeNs = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
                isoRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE),
                whiteLevel = whiteLevel,
                staticBlackLevel = staticBlack,
                focalLengthMm = focalLengths?.firstOrNull() ?: 3.96f,
                apertureFNumber = apertures?.firstOrNull() ?: 1.8f,
                characteristics = chars,
            )
        }
        return result.sortedBy { if (it.isFront) 1 else 0 }
    }

    fun buildFrameMeta(
        profile: CameraDeviceProfile,
        result: TotalCaptureResult?,
        deviceRotationDeg: Int,
        useGpuFinish: Boolean = true,
        autoLighting: Boolean = true,
        highlightGuard: Boolean = true,
        detailPreset: Int = DetailPreset.BALANCED.id,
        zoomRatio: Float = 1.0f,
    ): FrameCaptureMeta {
        // Dynamic black level (falls back to static sensor pattern).
        val black = result?.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.copyOf(4)
            ?: profile.staticBlackLevel.copyOf(4)

        // White balance gains from RggbChannelVector (normalized to green average = 1.0).
        val gainsVec = result?.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val wbGains = if (gainsVec != null) {
            val gAvg = ((gainsVec.greenEven + gainsVec.greenOdd) * 0.5f).coerceAtLeast(1e-3f)
            floatArrayOf(
                (gainsVec.red / gAvg).coerceIn(0.6f, 4.5f),
                (gainsVec.greenEven / gAvg).coerceIn(0.7f, 1.5f),
                (gainsVec.greenOdd / gAvg).coerceIn(0.7f, 1.5f),
                (gainsVec.blue / gAvg).coerceIn(0.6f, 4.5f),
            )
        } else {
            floatArrayOf(1.8f, 1.0f, 1.0f, 1.6f)
        }

        // Prefer calibrated SENSOR_FORWARD_MATRIX1/2 CCT interpolation; fallback to COLOR_CORRECTION_TRANSFORM.
        val ccm = extractCalibratedCcm(profile.characteristics, result, wbGains)

        // Standard Camera2 SENSOR_NOISE_PROFILE: [S, O] already in [0..1] linear space including gain!
        val (noiseArr, noiseFromHal) = extractNoiseProfile(result)

        // Lens Shading Correction map (R, G_even, G_odd, B).
        val lscMap: LensShadingMap? = result?.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
        var lscGains: FloatArray? = null
        var lscRows = 0
        var lscCols = 0
        if (lscMap != null && lscMap.rowCount >= 2 && lscMap.columnCount >= 2) {
            val count = lscMap.rowCount * lscMap.columnCount * 4
            val arr = FloatArray(count)
            lscMap.copyGainFactors(arr, 0)
            lscGains = arr
            lscRows = lscMap.rowCount
            lscCols = lscMap.columnCount
        }

        val iso = result?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100
        val expNs = result?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 16_666_667L

        val jpegOrientation = computeJpegOrientation(
            profile.sensorOrientation,
            deviceRotationDeg,
            profile.isFront
        )

        val (hasFace, faceRectNorm) = extractPrimaryFaceRect(result, profile.activeArray)

        return FrameCaptureMeta(
            width = profile.rawSize.width,
            height = profile.rawSize.height,
            cfaPattern = profile.cfaPattern,
            blackLevel = black,
            whiteLevel = profile.whiteLevel,
            wbGains = wbGains,
            ccm = ccm,
            noiseProfile = noiseArr,
            noiseFromHal = noiseFromHal,
            lscGains = lscGains,
            lscRows = lscRows,
            lscCols = lscCols,
            iso = iso,
            exposureTimeNs = expNs,
            rotationDeg = jpegOrientation,
            isFront = profile.isFront,
            useGpuFinish = useGpuFinish,
            autoLighting = autoLighting,
            highlightGuard = highlightGuard,
            detailPreset = detailPreset,
            zoomRatio = zoomRatio.coerceIn(1.0f, profile.maxDigitalZoom),
            hasFace = hasFace,
            faceRect = faceRectNorm,
            focalLengthMm = profile.focalLengthMm,
            apertureFNumber = profile.apertureFNumber,
            captureResult = result,
        )
    }

    private fun extractNoiseProfile(result: TotalCaptureResult?): Pair<FloatArray, Boolean> {
        val out = FloatArray(8)
        val pairs = result?.get(CaptureResult.SENSOR_NOISE_PROFILE) ?: return out to false
        if (pairs.size < 4) return out to false
        var anyPositive = false
        for (i in 0 until 4) {
            val s = pairs[i].first.toFloat().coerceAtLeast(0f)
            val o = pairs[i].second.toFloat().coerceAtLeast(0f)
            if (s.isFinite() && o.isFinite()) {
                out[i * 2 + 0] = s
                out[i * 2 + 1] = o
                if (s > 1e-8f || o > 1e-8f) anyPositive = true
            }
        }
        return if (anyPositive) (out to true) else (FloatArray(8) to false)
    }

    private fun extractCalibratedCcm(
        chars: CameraCharacteristics,
        result: TotalCaptureResult?,
        wbGains: FloatArray,
    ): FloatArray {
        val fm1 = colorTransformToFloatArray(chars.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1))
        val fm2 = colorTransformToFloatArray(chars.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2))
        val ct1 = colorTransformToFloatArray(chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1))
        val ct2 = colorTransformToFloatArray(chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2))
        val ill1 = chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1)?.toInt() ?: 0
        val ill2 = chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt() ?: 0

        if (fm1 != null) {
            val fm = if (fm2 != null && ill1 != 0 && ill2 != 0 && ill1 != ill2) {
                val cct1 = illuminantToCct(ill1)
                val cct2 = illuminantToCct(ill2)
                val estCct = solveCctMcCamy(wbGains, ct1, ct2, cct1, cct2)
                val m1 = 1_000_000f / cct1
                val m2 = 1_000_000f / cct2
                val m = 1_000_000f / estCct
                val t = ((m - m1) / (m2 - m1)).coerceIn(0f, 1f)
                FloatArray(9) { i -> fm1[i] * (1f - t) + fm2[i] * t }
            } else {
                fm1
            }
            val camToSrgb = mul3x3(XYZ_D50_TO_SRGB, fm)
            if (isSaneCcm(camToSrgb)) {
                return camToSrgb
            }
        }

        return extractCcmFallback(result?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM))
    }

    // DNG spec iterative McCamy CCT solver from camera neutral [1/wbR, 1, 1/wbB].
    private fun solveCctMcCamy(
        wbGains: FloatArray,
        ct1: FloatArray?,
        ct2: FloatArray?,
        cct1: Float,
        cct2: Float,
    ): Float {
        if (ct1 == null || ct2 == null) {
            return (2600f + (wbGains[3] / wbGains[0].coerceAtLeast(0.2f)) * 2200f).coerceIn(2400f, 7500f)
        }
        val neutR = 1f / wbGains[0].coerceAtLeast(0.2f)
        val neutG = 1f / (((wbGains[1] + wbGains[2]) * 0.5f).coerceAtLeast(0.2f))
        val neutB = 1f / wbGains[3].coerceAtLeast(0.2f)
        val m1 = 1_000_000f / cct1
        val m2 = 1_000_000f / cct2

        var cct = 4800f
        repeat(4) {
            val m = 1_000_000f / cct.coerceIn(2000f, 10000f)
            val t = ((m - m1) / (m2 - m1)).coerceIn(0f, 1f)
            val ct = FloatArray(9) { i -> ct1[i] * (1f - t) + ct2[i] * t }
            val xyzToCam = invert3x3(ct) ?: return cct
            val x = xyzToCam[0] * neutR + xyzToCam[1] * neutG + xyzToCam[2] * neutB
            val y = xyzToCam[3] * neutR + xyzToCam[4] * neutG + xyzToCam[5] * neutB
            val z = xyzToCam[6] * neutR + xyzToCam[7] * neutG + xyzToCam[8] * neutB
            val s = x + y + z
            if (!s.isFinite() || s <= 1e-5f) return cct
            val cx = x / s
            val cy = y / s
            val denom = 0.1858f - cy
            if (abs(denom) < 1e-4f) return cct
            val n = (cx - 0.3320f) / denom
            val next = 449f * n * n * n + 3525f * n * n - 6823.3f * n + 5520.33f
            if (!next.isFinite()) return cct
            cct = next.coerceIn(2300f, 8000f)
        }
        return cct
    }

    private fun invert3x3(m: FloatArray): FloatArray? {
        val a = m[0]; val b = m[1]; val c = m[2]
        val d = m[3]; val e = m[4]; val f = m[5]
        val g = m[6]; val h = m[7]; val k = m[8]
        val det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
        if (!det.isFinite() || abs(det) < 1e-6f) return null
        val inv = 1f / det
        return floatArrayOf(
            (e * k - f * h) * inv, (c * h - b * k) * inv, (b * f - c * e) * inv,
            (f * g - d * k) * inv, (a * k - c * g) * inv, (c * d - a * f) * inv,
            (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv,
        )
    }

    private fun isSaneCcm(m: FloatArray): Boolean {
        for (v in m) {
            if (!v.isFinite() || abs(v) > 6f) return false
        }
        val rSum = m[0] + m[1] + m[2]
        val gSum = m[3] + m[4] + m[5]
        val bSum = m[6] + m[7] + m[8]
        return rSum in 0.55f..1.65f && gSum in 0.55f..1.65f && bSum in 0.55f..1.65f
    }

    private fun illuminantToCct(code: Int): Float = when (code) {
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_A,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_TUNGSTEN -> 2856f
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D50 -> 5003f
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D55 -> 5503f
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAYLIGHT,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D65 -> 6504f
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D75 -> 7504f
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_COOL_WHITE_FLUORESCENT -> 4200f
        else -> 5000f
    }

    private fun mul3x3(a: FloatArray, b: FloatArray): FloatArray {
        val out = FloatArray(9)
        for (r in 0..2) {
            for (c in 0..2) {
                out[r * 3 + c] =
                    a[r * 3 + 0] * b[0 * 3 + c] +
                    a[r * 3 + 1] * b[1 * 3 + c] +
                    a[r * 3 + 2] * b[2 * 3 + c]
            }
        }
        return out
    }

    private fun colorTransformToFloatArray(transform: ColorSpaceTransform?): FloatArray? {
        if (transform == null) return null
        val m = FloatArray(9)
        var nonZero = false
        for (row in 0..2) {
            for (col in 0..2) {
                val r = transform.getElement(col, row)
                val v = if (r.denominator != 0) r.numerator.toFloat() / r.denominator.toFloat() else 0f
                m[row * 3 + col] = v
                if (abs(v) > 1e-4f) nonZero = true
            }
        }
        return if (nonZero) m else null
    }

    private fun extractCcmFallback(transform: ColorSpaceTransform?): FloatArray {
        val fallback = floatArrayOf(
            1.65f, -0.55f, -0.10f,
            -0.25f, 1.45f, -0.20f,
            0.02f, -0.42f, 1.40f,
        )
        return colorTransformToFloatArray(transform) ?: fallback
    }

    private fun extractPrimaryFaceRect(result: TotalCaptureResult?, activeArray: Rect): Pair<Boolean, FloatArray> {
        val out = FloatArray(4)
        val faces = result?.get(CaptureResult.STATISTICS_FACES) ?: return false to out
        val best = faces.maxByOrNull { it.score } ?: return false to out
        val b = best.bounds ?: return false to out
        val aw = activeArray.width().coerceAtLeast(1).toFloat()
        val ah = activeArray.height().coerceAtLeast(1).toFloat()
        out[0] = ((b.left - activeArray.left) / aw).coerceIn(0f, 1f)
        out[1] = ((b.top - activeArray.top) / ah).coerceIn(0f, 1f)
        out[2] = ((b.right - activeArray.left) / aw).coerceIn(0f, 1f)
        out[3] = ((b.bottom - activeArray.top) / ah).coerceIn(0f, 1f)
        val valid = (out[2] - out[0] > 0.04f) && (out[3] - out[1] > 0.04f)
        return valid to out
    }

    private fun computeJpegOrientation(sensorOrientation: Int, deviceRotationDeg: Int, isFront: Boolean): Int {
        // OrientationEventListener reports clockwise physical device angle (0/90/180/270).
        // Rear uses (sensor + device) % 360; front (rotated before horizontal mirror) uses (sensor - device + 360) % 360.
        return if (isFront) {
            (sensorOrientation - deviceRotationDeg + 360) % 360
        } else {
            (sensorOrientation + deviceRotationDeg) % 360
        }
    }

    fun buildDiagnosticsReport(
        cameraManager: CameraManager,
        activeCameraId: String?,
        lastResult: TotalCaptureResult?,
    ): String {
        val sb = StringBuilder()
        sb.appendLine("=== Redmi17Cam v0.3.0 Hardware Diagnostics ===")
        sb.appendLine("Model: ${Build.MODEL} (${Build.DEVICE})  Brand: ${Build.BRAND}")
        sb.appendLine("Hardware: ${Build.HARDWARE}  Board: ${Build.BOARD}")
        sb.appendLine("Android: ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})")
        sb.appendLine("Fingerprint: ${Build.FINGERPRINT}")
        sb.appendLine()

        for (id in cameraManager.cameraIdList) {
            val chars = cameraManager.getCameraCharacteristics(id)
            val facing = when (chars.get(CameraCharacteristics.LENS_FACING)) {
                CameraCharacteristics.LENS_FACING_BACK -> "BACK"
                CameraCharacteristics.LENS_FACING_FRONT -> "FRONT"
                else -> "EXTERNAL"
            }
            val hwLevel = when (chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)) {
                CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
                CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
                CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
                else -> "OTHER"
            }
            sb.appendLine("--- Camera ID $id ($facing, $hwLevel) ---")
            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val rawSizes = map?.getOutputSizes(ImageFormat.RAW_SENSOR)?.joinToString { "${it.width}x${it.height}" } ?: "none"
            sb.appendLine("RAW_SENSOR sizes: $rawSizes")

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val maxMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                val maxRaw = maxMap?.getOutputSizes(ImageFormat.RAW_SENSOR)?.joinToString { "${it.width}x${it.height}" } ?: "none"
                val maxJpeg = maxMap?.getOutputSizes(ImageFormat.JPEG)?.joinToString { "${it.width}x${it.height}" } ?: "none"
                sb.appendLine("MAX_RES RAW_SENSOR (50MP check): $maxRaw")
                sb.appendLine("MAX_RES JPEG (50MP check): $maxJpeg")
            }

            sb.appendLine("ActiveArray: ${chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)}")
            sb.appendLine("PixelArray: ${chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)}")
            sb.appendLine("PhysicalSize: ${chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)}")
            sb.appendLine("CFA: ${chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)}  WhiteLevel: ${chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)}")
            sb.appendLine("ISO Range: ${chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)}  ExpRangeNs: ${chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)}")
            sb.appendLine("LSC Modes: ${chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES)?.contentToString()}")
            sb.appendLine("ForwardMatrix1 present: ${chars.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1) != null}")
            sb.appendLine("ForwardMatrix2 present: ${chars.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2) != null}")
            sb.appendLine("RefIlluminant1/2: ${chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1)} / ${chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)}")

            val vendorKeys = chars.keys.map { it.name }.filter { !it.startsWith("android.") }.sorted()
            sb.appendLine("Vendor characteristic keys (${vendorKeys.size}):")
            vendorKeys.take(60).forEach { sb.appendLine("  $it") }
            if (vendorKeys.size > 60) sb.appendLine("  ... (+${vendorKeys.size - 60} more)")
            sb.appendLine()
        }

        sb.appendLine("--- Last CaptureResult (activeCamera=$activeCameraId) ---")
        if (lastResult == null) {
            sb.appendLine("No CaptureResult recorded yet.")
        } else {
            sb.appendLine("ISO: ${lastResult.get(CaptureResult.SENSOR_SENSITIVITY)}  ExpNs: ${lastResult.get(CaptureResult.SENSOR_EXPOSURE_TIME)}")
            sb.appendLine("ColorGains: ${lastResult.get(CaptureResult.COLOR_CORRECTION_GAINS)}")
            sb.appendLine("ColorTransform: ${colorTransformToFloatArray(lastResult.get(CaptureResult.COLOR_CORRECTION_TRANSFORM))?.joinToString { String.format(Locale.US, "%.3f", it) }}")
            val lsc = lastResult.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
            sb.appendLine("LSC Map: ${if (lsc != null) "${lsc.rowCount}x${lsc.columnCount} centerG=${lsc.getGainFactor(1, lsc.columnCount / 2, lsc.rowCount / 2)} cornerG=${lsc.getGainFactor(1, 0, 0)}" else "null"}")
            val np = lastResult.get(CaptureResult.SENSOR_NOISE_PROFILE)
            sb.appendLine("NoiseProfile: ${np?.joinToString { "(S=${it.first}, O=${it.second})" } ?: "null"}")
            val dynBl = lastResult.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
            sb.appendLine("DynamicBlackLevel: ${dynBl?.contentToString() ?: "null"}")
        }
        return sb.toString()
    }
}

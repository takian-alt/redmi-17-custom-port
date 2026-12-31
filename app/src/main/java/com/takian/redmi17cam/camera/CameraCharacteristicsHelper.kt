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
import android.util.Range
import android.util.Rational
import android.util.Size
import kotlin.math.abs

object CameraCharacteristicsHelper {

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
                sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: if (facing == CameraCharacteristics.LENS_FACING_FRONT) 270 else 90,
                hasFlash = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true,
                hasAutoFocus = hasAutoFocus,
                hasMacroFocus = hasMacroFocus,
                maxAfRegions = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0,
                maxAeRegions = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0,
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

        // Camera-to-linear-sRGB CCM from COLOR_CORRECTION_TRANSFORM (with sensible fallback).
        val ccm = extractCcm(result?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM))

        val iso = result?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100
        val expNs = result?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 16_666_667L

        val jpegOrientation = computeJpegOrientation(
            profile.sensorOrientation,
            deviceRotationDeg,
            profile.isFront
        )

        return FrameCaptureMeta(
            width = profile.rawSize.width,
            height = profile.rawSize.height,
            cfaPattern = profile.cfaPattern,
            blackLevel = black,
            whiteLevel = profile.whiteLevel,
            wbGains = wbGains,
            ccm = ccm,
            iso = iso,
            exposureTimeNs = expNs,
            rotationDeg = jpegOrientation,
            isFront = profile.isFront,
            focalLengthMm = profile.focalLengthMm,
            apertureFNumber = profile.apertureFNumber,
            captureResult = result,
        )
    }

    private fun extractCcm(transform: ColorSpaceTransform?): FloatArray {
        val fallback = floatArrayOf(
            1.65f, -0.55f, -0.10f,
            -0.25f, 1.45f, -0.20f,
            0.02f, -0.42f, 1.40f,
        )
        if (transform == null) return fallback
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
        return if (nonZero) m else fallback
    }

    private fun computeJpegOrientation(sensorOrientation: Int, deviceRotationDeg: Int, isFront: Boolean): Int {
        return if (isFront) {
            (sensorOrientation + deviceRotationDeg) % 360
        } else {
            (sensorOrientation - deviceRotationDeg + 360) % 360
        }
    }
}

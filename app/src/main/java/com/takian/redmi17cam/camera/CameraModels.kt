package com.takian.redmi17cam.camera

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.TotalCaptureResult
import android.net.Uri
import android.util.Range
import android.util.Rational
import android.util.Size

enum class ColorProfile(val id: Int, val label: String) {
    PIXEL(0, "Pixel"),
    IPHONE(1, "iPhone"),
}

enum class CaptureMode(val id: Int, val label: String, val defaultBackFrames: Int, val defaultFrontFrames: Int) {
    HDR_PLUS(0, "HDR+", 6, 5),
    NIGHT(1, "Night", 10, 8),
}

enum class FlashMode(val label: String) {
    OFF("Off"),
    AUTO("Auto"),
    ON("On"),
}

enum class FocusModeOption(val label: String) {
    AUTO("AF"),
    MACRO("Macro"),
}

data class CameraDeviceProfile(
    val cameraId: String,
    val isFront: Boolean,
    val rawSize: Size,
    val previewSize: Size,
    val activeArray: Rect,
    val cfaPattern: Int, // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    val cfaName: String,
    val sensorOrientation: Int,
    val hasFlash: Boolean,
    val hasAutoFocus: Boolean,
    val hasMacroFocus: Boolean,
    val maxAfRegions: Int,
    val maxAeRegions: Int,
    val aeCompRange: Range<Int>,
    val aeCompStep: Rational,
    val exposureRangeNs: Range<Long>?,
    val isoRange: Range<Int>?,
    val whiteLevel: Float,
    val staticBlackLevel: FloatArray,
    val focalLengthMm: Float,
    val apertureFNumber: Float,
    val characteristics: CameraCharacteristics,
)

data class FrameCaptureMeta(
    val width: Int,
    val height: Int,
    val cfaPattern: Int,
    val blackLevel: FloatArray,
    val whiteLevel: Float,
    val wbGains: FloatArray,
    val ccm: FloatArray,
    val iso: Int,
    val exposureTimeNs: Long,
    val rotationDeg: Int,
    val isFront: Boolean,
    val focalLengthMm: Float,
    val apertureFNumber: Float,
    val captureResult: TotalCaptureResult?,
)

data class IspStats(
    val framesAccepted: Int,
    val framesRejected: Int,
    val avgTileWeight: Float,
    val alignMs: Double,
    val mergeMs: Double,
    val finishMs: Double,
    val peakRssMb: Double,
    val gainmapMinLog2: Float,
    val gainmapMaxLog2: Float,
)

data class CameraUiState(
    val hasCameraPermission: Boolean = false,
    val isFrontCamera: Boolean = false,
    val cameraLabel: String = "12.6 MP • RGGB",
    val previewAspectRatio: Float = 3f / 4f,
    val captureMode: CaptureMode = CaptureMode.HDR_PLUS,
    val colorProfile: ColorProfile = ColorProfile.PIXEL,
    val flashMode: FlashMode = FlashMode.OFF,
    val focusMode: FocusModeOption = FocusModeOption.AUTO,
    val ultraHdrEnabled: Boolean = false,
    val saveDngEnabled: Boolean = false,
    val showDebugStats: Boolean = false,
    val frameCountOverride: Int = 0, // 0 = automatic per mode/camera
    val evIndex: Int = 0,
    val evMinIndex: Int = -24,
    val evMaxIndex: Int = 24,
    val evStepFloat: Float = 1f / 6f,
    val hasFlash: Boolean = true,
    val hasMacroFocus: Boolean = true,
    val isCapturing: Boolean = false,
    val isProcessing: Boolean = false,
    val statusMessage: String = "",
    val lastSavedUri: Uri? = null,
    val lastStats: IspStats? = null,
    val errorMessage: String? = null,
    val showSettingsSheet: Boolean = false,
)

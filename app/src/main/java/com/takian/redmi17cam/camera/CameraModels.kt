package com.takian.redmi17cam.camera

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.TotalCaptureResult
import android.net.Uri
import android.util.Range
import android.util.Rational
import android.util.Size

enum class ColorProfile(val id: Int, val label: String) {
    SIGNATURE(2, "Signature"),
    PIXEL(0, "Pixel"),
    IPHONE(1, "iPhone"),
}

enum class CaptureMode(val id: Int, val label: String, val defaultBackFrames: Int, val defaultFrontFrames: Int) {
    HDR_PLUS(0, "HDR+", 6, 5),
    NIGHT(1, "Night", 8, 6), // 8/6 frames balance strong Wiener NR with snappy capture & zero HAL stall
}

enum class FlashMode(val label: String) {
    OFF("Off"),
    AUTO("Auto"),
    ON("On"),
}

enum class FocusModeOption(val label: String) {
    AUTO("AF"),
    MACRO("Macro"),
    LOCK("AF-L"),
    INFINITY("∞"),
}

enum class DetailPreset(val id: Int, val label: String) {
    NATURAL(0, "Soft"),
    BALANCED(1, "Auto"),
    CRISP(2, "Crisp"),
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
    val supportsLscMap: Boolean,
    val supportsZsl: Boolean,
    val maxAfRegions: Int,
    val maxAeRegions: Int,
    val faceDetectMode: Int,
    val maxDigitalZoom: Float,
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
    val noiseProfile: FloatArray = FloatArray(8), // [S0,O0, S1,O1, S2,O2, S3,O3] in [0..1] linear (gain included)
    val noiseFromHal: Boolean = false,
    val lscGains: FloatArray? = null,
    val lscRows: Int = 0,
    val lscCols: Int = 0,
    val iso: Int,
    val exposureTimeNs: Long,
    val rotationDeg: Int,
    val isFront: Boolean,
    val useGpuFinish: Boolean = true,
    val autoLighting: Boolean = true,
    val highlightGuard: Boolean = true,
    val detailPreset: Int = DetailPreset.BALANCED.id,
    val zoomRatio: Float = 1.0f,
    val hasFace: Boolean = false,
    val faceRect: FloatArray = FloatArray(4), // normalized [x0, y0, x1, y1] in raw sensor coords
    val naturalBlend: Float = 0f,             // [0..1] Auto Rich -> Natural portrait blend
    val dehazeBlackShift: Float = 0f,         // [0..0.025] replaces built-in front anchor when > 0
    val telemetryComment: String = "",        // Plain ASCII EXIF TAG_USER_COMMENT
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
    val hotPixelsFixed: Int = 0,
    val lscApplied: Boolean = false,
    val noiseProfileFromHal: Boolean = false,
    val usedVulkanGpu: Boolean = false,
    val subpixelActive: Boolean = false,
)

data class CameraUiState(
    val hasCameraPermission: Boolean = false,
    val isFrontCamera: Boolean = false,
    val cameraLabel: String = "12.6 MP • RGGB",
    val previewAspectRatio: Float = 3f / 4f,
    val captureMode: CaptureMode = CaptureMode.HDR_PLUS,
    val colorProfile: ColorProfile = ColorProfile.SIGNATURE,
    val flashMode: FlashMode = FlashMode.OFF,
    val focusMode: FocusModeOption = FocusModeOption.AUTO,
    val zoomRatio: Float = 1.0f,
    val maxDigitalZoom: Float = 4.0f,
    val autoLightingEnabled: Boolean = true,
    val highlightGuardEnabled: Boolean = true,
    val detailPreset: DetailPreset = DetailPreset.BALANCED,
    val ultraHdrEnabled: Boolean = false,
    val saveDngEnabled: Boolean = false,
    val mirrorSelfieEnabled: Boolean = true,
    val screenFlashEnabled: Boolean = false,
    val selfTimerSeconds: Int = 0, // 0, 3, 10
    val showGridOverlay: Boolean = false,
    val useGpuFinish: Boolean = true,
    val showDebugStats: Boolean = false,
    val frameCountOverride: Int = 0, // 0 = automatic per mode/camera
    val evIndex: Int = 0,
    val evMinIndex: Int = -24,
    val evMaxIndex: Int = 24,
    val evStepFloat: Float = 1f / 6f,
    val hasFlash: Boolean = true,
    val hasMacroFocus: Boolean = true,
    val isCapturing: Boolean = false,
    val burstCurrentFrame: Int = 0,
    val burstTotalFrames: Int = 0,
    val isProcessing: Boolean = false,
    val processingQueueCount: Int = 0,
    val isQueueFull: Boolean = false,
    val statusMessage: String = "",
    val lastSavedUri: Uri? = null,
    val lastStats: IspStats? = null,
    val previewIso: Int = 0,
    val errorMessage: String? = null,
    val showSettingsSheet: Boolean = false,
)

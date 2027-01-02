package com.takian.redmi17cam.ui

import android.app.ActivityManager
import android.app.Application
import android.content.Context
import android.graphics.SurfaceTexture
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.takian.redmi17cam.camera.Camera2BurstController
import com.takian.redmi17cam.camera.CameraDeviceProfile
import com.takian.redmi17cam.camera.CameraUiState
import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.DetailPreset
import com.takian.redmi17cam.camera.FlashMode
import com.takian.redmi17cam.camera.FocusModeOption
import com.takian.redmi17cam.camera.FrameCaptureMeta
import com.takian.redmi17cam.processing.BurstSpoolQueue
import com.takian.redmi17cam.processing.PhotoProcessor
import com.takian.redmi17cam.processing.SpooledBurstJob
import com.takian.redmi17cam.processing.SpooledFrame
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.util.Locale

class CameraViewModel(application: Application) : AndroidViewModel(application),
    Camera2BurstController.Listener {

    private val controller = Camera2BurstController(application, this)
    private val processor = PhotoProcessor(application)

    private val _uiState = MutableStateFlow(CameraUiState())
    val uiState: StateFlow<CameraUiState> = _uiState.asStateFlow()

    init {
        BurstSpoolQueue.cleanupOrphans(application, controller.cameras)
        viewModelScope.launch {
            BurstSpoolQueue.state.collect { q ->
                _uiState.update { state ->
                    val full = q.pendingCount >= BurstSpoolQueue.MAX_QUEUED_JOBS
                    val status = when {
                        state.isCapturing -> state.statusMessage
                        full -> "Queue full — finishing previous shot…"
                        q.pendingCount > 0 -> if (q.pendingCount == 1) "Processing in background…" else "Processing ${q.pendingCount} photos…"
                        q.lastStatus.isNotEmpty() -> q.lastStatus
                        else -> state.statusMessage
                    }
                    state.copy(
                        isProcessing = q.pendingCount > 0,
                        processingQueueCount = q.pendingCount,
                        isQueueFull = full,
                        statusMessage = status,
                        lastSavedUri = q.lastSavedUri ?: state.lastSavedUri,
                        lastStats = q.lastStats ?: state.lastStats,
                        errorMessage = q.lastError ?: state.errorMessage,
                    )
                }
            }
        }
    }

    private var surfaceTexture: SurfaceTexture? = null

    fun setPermissionGranted(granted: Boolean) {
        _uiState.update { it.copy(hasCameraPermission = granted) }
        if (granted) {
            surfaceTexture?.let { controller.openCamera(it, _uiState.value.isFrontCamera) }
        }
    }

    fun onPreviewSurfaceReady(texture: SurfaceTexture) {
        surfaceTexture = texture
        if (_uiState.value.hasCameraPermission) {
            controller.openCamera(texture, _uiState.value.isFrontCamera)
        }
    }

    fun onPreviewSurfaceDestroyed() {
        surfaceTexture = null
        controller.closeCamera()
    }

    fun onPause() {
        controller.closeCamera()
    }

    fun onResume() {
        if (_uiState.value.hasCameraPermission) {
            surfaceTexture?.let { controller.openCamera(it, _uiState.value.isFrontCamera) }
        }
    }

    fun onTrimMemory() {
        controller.onTrimMemory()
    }

    fun toggleCamera() {
        val targetFront = !_uiState.value.isFrontCamera
        _uiState.update { it.copy(isFrontCamera = targetFront, zoomRatio = 1.0f, previewIso = 0, errorMessage = null) }
        controller.setZoomRatio(1.0f)
        surfaceTexture?.let { controller.openCamera(it, targetFront) }
    }

    fun selectCaptureMode(mode: CaptureMode) {
        _uiState.update { it.copy(captureMode = mode) }
    }

    fun toggleColorProfile() {
        val next = when (_uiState.value.colorProfile) {
            ColorProfile.SIGNATURE -> ColorProfile.PIXEL
            ColorProfile.PIXEL -> ColorProfile.IPHONE
            ColorProfile.IPHONE -> ColorProfile.SIGNATURE
        }
        _uiState.update { it.copy(colorProfile = next) }
    }

    fun cycleFlashMode() {
        if (!_uiState.value.hasFlash) return
        val next = when (_uiState.value.flashMode) {
            FlashMode.OFF -> FlashMode.AUTO
            FlashMode.AUTO -> FlashMode.ON
            FlashMode.ON -> FlashMode.OFF
        }
        controller.setFlashMode(next)
        _uiState.update { it.copy(flashMode = next) }
    }

    fun cycleFocusMode() {
        val state = _uiState.value
        val next = when (state.focusMode) {
            FocusModeOption.AUTO -> if (state.hasMacroFocus) FocusModeOption.MACRO else FocusModeOption.LOCK
            FocusModeOption.MACRO -> FocusModeOption.LOCK
            FocusModeOption.LOCK -> FocusModeOption.INFINITY
            FocusModeOption.INFINITY -> FocusModeOption.AUTO
        }
        controller.setFocusMode(next)
        _uiState.update { it.copy(focusMode = next) }
    }

    fun setZoomRatio(zoom: Float) {
        val maxZ = _uiState.value.maxDigitalZoom
        val clamped = zoom.coerceIn(1.0f, maxZ)
        controller.setZoomRatio(clamped)
        _uiState.update { it.copy(zoomRatio = clamped) }
    }

    fun toggleAutoLighting() {
        _uiState.update { it.copy(autoLightingEnabled = !it.autoLightingEnabled) }
    }

    fun toggleHighlightGuard() {
        _uiState.update { it.copy(highlightGuardEnabled = !it.highlightGuardEnabled) }
    }

    fun setDetailPreset(preset: DetailPreset) {
        _uiState.update { it.copy(detailPreset = preset) }
    }

    fun toggleUltraHdr() {
        _uiState.update { it.copy(ultraHdrEnabled = !it.ultraHdrEnabled) }
    }

    fun toggleSaveDng() {
        _uiState.update { it.copy(saveDngEnabled = !it.saveDngEnabled) }
    }

    fun toggleMirrorSelfie() {
        _uiState.update { it.copy(mirrorSelfieEnabled = !it.mirrorSelfieEnabled) }
    }

    fun toggleScreenFlash() {
        _uiState.update { it.copy(screenFlashEnabled = !it.screenFlashEnabled) }
    }

    fun cycleSelfTimer() {
        _uiState.update { state ->
            val next = when (state.selfTimerSeconds) {
                0 -> 3
                3 -> 10
                else -> 0
            }
            state.copy(selfTimerSeconds = next)
        }
    }

    fun toggleGridOverlay() {
        _uiState.update { it.copy(showGridOverlay = !it.showGridOverlay) }
    }

    fun toggleGpuFinish() {
        _uiState.update { it.copy(useGpuFinish = !it.useGpuFinish) }
    }

    fun toggleDebugStats() {
        _uiState.update { it.copy(showDebugStats = !it.showDebugStats) }
    }

    fun exportDiagnostics() {
        viewModelScope.launch {
            val report = controller.buildDiagnosticsReport()
            val uri = processor.saveDiagnostics(report)
            if (uri != null) {
                _uiState.update {
                    it.copy(
                        showSettingsSheet = false,
                        statusMessage = "Saved Diagnostics to Downloads/Redmi17Cam",
                        errorMessage = null,
                    )
                }
            } else {
                _uiState.update {
                    it.copy(errorMessage = "Failed to export diagnostics report.")
                }
            }
        }
    }

    fun setFrameCountOverride(count: Int) {
        _uiState.update { it.copy(frameCountOverride = count) }
    }

    fun setSettingsSheetVisible(visible: Boolean) {
        _uiState.update { it.copy(showSettingsSheet = visible) }
    }

    fun setEvIndex(index: Int) {
        val state = _uiState.value
        val clamped = index.coerceIn(state.evMinIndex, state.evMaxIndex)
        controller.setEvIndex(clamped)
        _uiState.update { it.copy(evIndex = clamped) }
    }

    fun tapToFocus(normX: Float, normY: Float) {
        controller.tapToFocus(normX, normY)
    }

    fun clearError() {
        BurstSpoolQueue.clearLastError()
        _uiState.update { it.copy(errorMessage = null) }
    }

    fun onPreviewCenterLuma(luma01: Float) {
        controller.updatePreviewCenterLuma(luma01)
    }

    fun onPreviewHistogram(sample: com.takian.redmi17cam.camera.PreviewHistogramSample) {
        controller.updatePreviewHistogram(sample)
    }

    fun onPreviewMotionMad(mad01: Float) {
        controller.updatePreviewMotionMad(mad01)
    }

    fun onShutterPressed(deviceRotationDeg: Int) {
        val state = _uiState.value
        if (state.isCapturing || state.isQueueFull || BurstSpoolQueue.isQueueFull()) return
        _uiState.update { it.copy(isCapturing = true, statusMessage = "Capturing…", errorMessage = null) }
        controller.captureBurst(
            mode = state.captureMode,
            colorProfile = state.colorProfile,
            useGpuFinish = state.useGpuFinish,
            autoLighting = state.autoLightingEnabled,
            highlightGuard = state.highlightGuardEnabled,
            detailPreset = state.detailPreset.id,
            zoomRatio = state.zoomRatio,
            frameCountOverride = state.frameCountOverride,
            deviceRotationDeg = deviceRotationDeg,
        )
    }

    override fun onCameraOpened(profile: CameraDeviceProfile) {
        val mp = (profile.rawSize.width.toLong() * profile.rawSize.height.toLong()) / 1_000_000.0
        val label = String.format(Locale.US, "%.1f MP • %s", mp, profile.cfaName)
        val ratio = profile.previewSize.height.toFloat() / profile.previewSize.width.toFloat()
        _uiState.update {
            it.copy(
                isFrontCamera = profile.isFront,
                cameraLabel = label,
                previewAspectRatio = ratio.coerceIn(0.55f, 1.0f),
                hasFlash = profile.hasFlash,
                hasMacroFocus = profile.hasMacroFocus,
                maxDigitalZoom = profile.maxDigitalZoom,
                zoomRatio = it.zoomRatio.coerceIn(1.0f, profile.maxDigitalZoom),
                evMinIndex = profile.aeCompRange.lower,
                evMaxIndex = profile.aeCompRange.upper,
                evStepFloat = profile.aeCompStep.toFloat(),
                evIndex = it.evIndex.coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper),
                errorMessage = null,
            )
        }
    }

    override fun onPreviewIsoUpdated(iso: Int) {
        _uiState.update { state ->
            if (state.previewIso == iso) state else state.copy(previewIso = iso)
        }
    }

    override fun onBurstProgress(currentFrame: Int, totalFrames: Int) {
        _uiState.update {
            val isNight = it.captureMode == CaptureMode.NIGHT
            it.copy(
                isCapturing = currentFrame < totalFrames,
                burstCurrentFrame = currentFrame,
                burstTotalFrames = totalFrames,
                statusMessage = if (currentFrame < totalFrames) {
                    if (isNight) "Hold still $currentFrame/$totalFrames…" else "Capturing $currentFrame/$totalFrames…"
                } else {
                    "Queued for HDR+…"
                }
            )
        }
    }

    override fun onBurstSpooled(
        jobId: String,
        dir: File,
        frames: List<SpooledFrame>,
        meta: FrameCaptureMeta,
        cameraProfile: CameraDeviceProfile,
        colorProfile: ColorProfile,
        captureMode: CaptureMode,
    ) {
        val state = _uiState.value
        _uiState.update {
            it.copy(
                isCapturing = false,
                burstCurrentFrame = 0,
                burstTotalFrames = 0,
                statusMessage = if (it.processingQueueCount == 0) "Processing in background…" else "Processing ${it.processingQueueCount + 1} photos…",
            )
        }
        BurstSpoolQueue.enqueue(
            getApplication(),
            SpooledBurstJob(
                id = jobId,
                dir = dir,
                frames = frames,
                meta = meta,
                cameraProfile = cameraProfile,
                colorProfile = colorProfile,
                captureMode = captureMode,
                ultraHdrEnabled = state.ultraHdrEnabled,
                saveDngEnabled = state.saveDngEnabled,
                mirrorSelfie = state.mirrorSelfieEnabled,
            )
        )
    }

    override fun onBurstError(message: String) {
        _uiState.update {
            it.copy(isCapturing = false, burstCurrentFrame = 0, burstTotalFrames = 0, statusMessage = "", errorMessage = message)
        }
    }

    override fun onError(message: String) {
        _uiState.update { it.copy(errorMessage = message) }
    }

    override fun onCleared() {
        super.onCleared()
        controller.stopThread()
    }
}

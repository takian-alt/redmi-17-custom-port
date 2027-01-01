package com.takian.redmi17cam.ui

import android.app.Application
import android.graphics.SurfaceTexture
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.takian.redmi17cam.camera.Camera2BurstController
import com.takian.redmi17cam.camera.CameraDeviceProfile
import com.takian.redmi17cam.camera.CameraUiState
import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.FlashMode
import com.takian.redmi17cam.camera.FocusModeOption
import com.takian.redmi17cam.camera.FrameCaptureMeta
import com.takian.redmi17cam.processing.NativeIspBridge
import com.takian.redmi17cam.processing.PhotoProcessor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import java.util.Locale

class CameraViewModel(application: Application) : AndroidViewModel(application),
    Camera2BurstController.Listener {

    private val controller = Camera2BurstController(application, this)
    private val processor = PhotoProcessor(application)
    private val processingMutex = Mutex()

    private val _uiState = MutableStateFlow(CameraUiState())
    val uiState: StateFlow<CameraUiState> = _uiState.asStateFlow()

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
        _uiState.update { it.copy(isFrontCamera = targetFront, errorMessage = null) }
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

    fun toggleMacroFocus() {
        if (!_uiState.value.hasMacroFocus) return
        val next = if (_uiState.value.focusMode == FocusModeOption.AUTO) {
            FocusModeOption.MACRO
        } else {
            FocusModeOption.AUTO
        }
        controller.setFocusMode(next)
        _uiState.update { it.copy(focusMode = next) }
    }

    fun toggleUltraHdr() {
        _uiState.update { it.copy(ultraHdrEnabled = !it.ultraHdrEnabled) }
    }

    fun toggleSaveDng() {
        _uiState.update { it.copy(saveDngEnabled = !it.saveDngEnabled) }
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
        _uiState.update { it.copy(errorMessage = null) }
    }

    fun onShutterPressed(deviceRotationDeg: Int) {
        val state = _uiState.value
        if (state.isCapturing || state.isProcessing) return
        _uiState.update { it.copy(isCapturing = true, statusMessage = "Capturing…", errorMessage = null) }
        controller.captureBurst(
            mode = state.captureMode,
            colorProfile = state.colorProfile,
            useGpuFinish = state.useGpuFinish,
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
                evMinIndex = profile.aeCompRange.lower,
                evMaxIndex = profile.aeCompRange.upper,
                evStepFloat = profile.aeCompStep.toFloat(),
                evIndex = it.evIndex.coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper),
                errorMessage = null,
            )
        }
    }

    override fun onBurstProgress(currentFrame: Int, totalFrames: Int) {
        _uiState.update {
            it.copy(
                isCapturing = currentFrame < totalFrames,
                statusMessage = if (currentFrame < totalFrames) {
                    "Aligning $currentFrame/$totalFrames…"
                } else {
                    "Merging…"
                }
            )
        }
    }

    override fun onBurstReadyForFinish(
        handle: Long,
        meta: FrameCaptureMeta,
        cameraProfile: CameraDeviceProfile,
        colorProfile: ColorProfile,
        captureMode: CaptureMode,
    ) {
        val ultraHdr = _uiState.value.ultraHdrEnabled
        val saveDng = _uiState.value.saveDngEnabled

        viewModelScope.launch {
            if (!processingMutex.tryLock()) {
                NativeIspBridge.abortBurst(handle)
                _uiState.update { it.copy(isCapturing = false, statusMessage = "Busy — try again") }
                return@launch
            }
            try {
                _uiState.update {
                    it.copy(isCapturing = false, isProcessing = true, statusMessage = "Finishing ${colorProfile.label}…")
                }
                val saved = processor.finishAndSave(
                    handle = handle,
                    meta = meta,
                    cameraProfile = cameraProfile,
                    colorProfile = colorProfile,
                    captureMode = captureMode,
                    ultraHdrEnabled = ultraHdr,
                    saveDngEnabled = saveDng,
                )
                if (saved != null) {
                    val dngNote = if (saved.dngUri != null) " + DNG" else ""
                    val gpuNote = if (saved.stats.usedVulkanGpu) " • GPU" else ""
                    _uiState.update {
                        it.copy(
                            isProcessing = false,
                            statusMessage = "Saved (${colorProfile.label}$dngNote$gpuNote)",
                            lastSavedUri = saved.jpegUri,
                            lastStats = saved.stats,
                        )
                    }
                } else {
                    _uiState.update {
                        it.copy(
                            isProcessing = false,
                            statusMessage = "",
                            errorMessage = "Failed to process burst."
                        )
                    }
                }
            } finally {
                processingMutex.unlock()
            }
        }
    }

    override fun onBurstError(message: String) {
        _uiState.update {
            it.copy(isCapturing = false, isProcessing = false, statusMessage = "", errorMessage = message)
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

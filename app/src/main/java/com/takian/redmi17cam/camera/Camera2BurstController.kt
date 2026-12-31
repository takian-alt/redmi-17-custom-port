package com.takian.redmi17cam.camera

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import com.takian.redmi17cam.processing.NativeIspBridge
import kotlin.math.roundToInt

/**
 * Dedicated Camera2 LEVEL_3 controller for Redmi 17 (RGGB back / BGGR front).
 * Streams each incoming RAW_SENSOR Image straight into libredmi17isp.so and closes it
 * immediately so RAM stays strictly bounded on 4 GB devices.
 */
class Camera2BurstController(
    context: Context,
    private val listener: Listener,
) {
    interface Listener {
        fun onCameraOpened(profile: CameraDeviceProfile)
        fun onBurstProgress(currentFrame: Int, totalFrames: Int)
        fun onBurstReadyForFinish(
            handle: Long,
            meta: FrameCaptureMeta,
            cameraProfile: CameraDeviceProfile,
            colorProfile: ColorProfile,
            captureMode: CaptureMode,
        )
        fun onBurstError(message: String)
        fun onError(message: String)
    }

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    val cameras: List<CameraDeviceProfile> = CameraCharacteristicsHelper.discoverCameras(cameraManager)

    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewSurface: Surface? = null
    private var rawImageReader: ImageReader? = null
    private var activeProfile: CameraDeviceProfile? = null
    private var previewSurfaceTexture: SurfaceTexture? = null

    @Volatile private var latestPreviewResult: TotalCaptureResult? = null
    private var currentEvIndex: Int = 0
    private var currentFlashMode: FlashMode = FlashMode.OFF
    private var currentFocusMode: FocusModeOption = FocusModeOption.AUTO

    // Active streaming burst state (accessed on backgroundHandler thread).
    private var activeBurstHandle: Long = 0L
    private var activeBurstMeta: FrameCaptureMeta? = null
    private var activeBurstMode: CaptureMode = CaptureMode.HDR_PLUS
    private var activeBurstColorProfile: ColorProfile = ColorProfile.PIXEL
    private var activeBurstExpected: Int = 0
    private var activeBurstReceived: Int = 0
    private var burstInProgress: Boolean = false

    fun currentProfile(): CameraDeviceProfile? = activeProfile

    fun startThread() {
        if (backgroundThread != null) return
        backgroundThread = HandlerThread("Redmi17Cam2").also { it.start() }
        backgroundHandler = Handler(backgroundThread!!.looper)
    }

    fun stopThread() {
        closeCamera()
        backgroundThread?.quitSafely()
        try {
            backgroundThread?.join(1500)
        } catch (_: InterruptedException) {
        }
        backgroundThread = null
        backgroundHandler = null
    }

    @SuppressLint("MissingPermission")
    fun openCamera(surfaceTexture: SurfaceTexture, isFront: Boolean) {
        startThread()
        val handler = backgroundHandler ?: return
        val profile = cameras.firstOrNull { it.isFront == isFront } ?: cameras.firstOrNull()
        if (profile == null) {
            listener.onError("No Camera2 RAW_SENSOR camera found on this device.")
            return
        }

        closeCamera()
        activeProfile = profile
        previewSurfaceTexture = surfaceTexture
        surfaceTexture.setDefaultBufferSize(profile.previewSize.width, profile.previewSize.height)
        previewSurface = Surface(surfaceTexture)

        // Small maxImages = 3 keeps RAW ImageReader memory strictly bounded on 4 GB RAM.
        rawImageReader = ImageReader.newInstance(
            profile.rawSize.width,
            profile.rawSize.height,
            ImageFormat.RAW_SENSOR,
            3
        ).apply {
            setOnImageAvailableListener(::onRawImageAvailable, handler)
        }

        try {
            cameraManager.openCamera(
                profile.cameraId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(camera: CameraDevice) {
                        cameraDevice = camera
                        createDualStreamSession(camera, profile, handler)
                    }

                    override fun onDisconnected(camera: CameraDevice) {
                        camera.close()
                        cameraDevice = null
                    }

                    override fun onError(camera: CameraDevice, error: Int) {
                        camera.close()
                        cameraDevice = null
                        listener.onError("Camera open error ($error).")
                    }
                },
                handler
            )
        } catch (e: Exception) {
            Log.e(TAG, "Failed to open camera ${profile.cameraId}", e)
            listener.onError("Failed to open camera: ${e.message}")
        }
    }

    private fun createDualStreamSession(
        camera: CameraDevice,
        profile: CameraDeviceProfile,
        handler: Handler,
    ) {
        val pSurface = previewSurface ?: return
        val rSurface = rawImageReader?.surface ?: return
        val stateCb = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) {
                captureSession = session
                updateRepeatingPreview()
                listener.onCameraOpened(profile)
            }

            override fun onConfigureFailed(session: CameraCaptureSession) {
                listener.onError("Failed to configure Preview + RAW_SENSOR session.")
            }
        }

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val config = SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    listOf(OutputConfiguration(pSurface), OutputConfiguration(rSurface)),
                    { cmd -> handler.post(cmd) },
                    stateCb
                )
                camera.createCaptureSession(config)
            } else {
                @Suppress("DEPRECATION")
                camera.createCaptureSession(listOf(pSurface, rSurface), stateCb, handler)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Session creation failed", e)
            listener.onError("Session error: ${e.message}")
        }
    }

    fun setEvIndex(evIndex: Int) {
        val profile = activeProfile ?: return
        currentEvIndex = evIndex.coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
        updateRepeatingPreview()
    }

    fun setFlashMode(mode: FlashMode) {
        currentFlashMode = mode
        updateRepeatingPreview()
    }

    fun setFocusMode(mode: FocusModeOption) {
        currentFocusMode = mode
        updateRepeatingPreview()
    }

    fun tapToFocus(normX: Float, normY: Float) {
        val camera = cameraDevice ?: return
        val session = captureSession ?: return
        val pSurface = previewSurface ?: return
        val profile = activeProfile ?: return
        val handler = backgroundHandler ?: return
        if (!profile.hasAutoFocus || profile.maxAfRegions <= 0) return

        val rect = computeMeteringRect(profile.activeArray, profile.sensorOrientation, normX, normY)
        val metering = arrayOf(MeteringRectangle(rect, MeteringRectangle.METERING_WEIGHT_MAX))

        try {
            val triggerBuilder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(pSurface)
                applyBaseControls(this, profile, isBurst = false, targetMode = CaptureMode.HDR_PLUS)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO)
                set(CaptureRequest.CONTROL_AF_REGIONS, metering)
                if (profile.maxAeRegions > 0) {
                    set(CaptureRequest.CONTROL_AE_REGIONS, metering)
                }
                set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
            }
            session.capture(triggerBuilder.build(), null, handler)
        } catch (e: Exception) {
            Log.w(TAG, "tapToFocus failed", e)
        }
    }

    private fun updateRepeatingPreview() {
        val camera = cameraDevice ?: return
        val session = captureSession ?: return
        val pSurface = previewSurface ?: return
        val profile = activeProfile ?: return
        val handler = backgroundHandler ?: return

        try {
            val builder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(pSurface)
                applyBaseControls(this, profile, isBurst = false, targetMode = CaptureMode.HDR_PLUS)
            }
            session.setRepeatingRequest(
                builder.build(),
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult,
                    ) {
                        latestPreviewResult = result
                    }
                },
                handler
            )
        } catch (e: Exception) {
            Log.w(TAG, "updateRepeatingPreview failed", e)
        }
    }

    fun captureBurst(
        mode: CaptureMode,
        colorProfile: ColorProfile,
        frameCountOverride: Int,
        deviceRotationDeg: Int,
    ) {
        val handler = backgroundHandler ?: return
        handler.post {
            if (burstInProgress) return@post
            val camera = cameraDevice ?: return@post
            val session = captureSession ?: return@post
            val rSurface = rawImageReader?.surface ?: return@post
            val profile = activeProfile ?: return@post

            val numFrames = if (frameCountOverride in 2..12) {
                frameCountOverride
            } else if (profile.isFront) {
                mode.defaultFrontFrames
            } else {
                mode.defaultBackFrames
            }

            activeBurstHandle = 0L
            activeBurstMode = mode
            activeBurstColorProfile = colorProfile
            activeBurstExpected = numFrames
            activeBurstReceived = 0
            activeBurstMeta = CameraCharacteristicsHelper.buildFrameMeta(
                profile = profile,
                result = latestPreviewResult,
                deviceRotationDeg = deviceRotationDeg
            )
            burstInProgress = true
            listener.onBurstProgress(0, numFrames)

            try {
                val requests = ArrayList<CaptureRequest>(numFrames)
                for (i in 0 until numFrames) {
                    val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                        addTarget(rSurface)
                        applyBaseControls(this, profile, isBurst = true, targetMode = mode)
                        // Disable HAL sharpening/NR on RAW path (minimal interference).
                        set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
                        set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
                    }.build()
                    requests += req
                }

                session.captureBurst(
                    requests,
                    object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            result: TotalCaptureResult,
                        ) {
                            // Keep freshest result for DNG metadata if we haven't finished yet.
                            if (activeBurstMeta?.captureResult == null) {
                                activeBurstMeta = CameraCharacteristicsHelper.buildFrameMeta(
                                    profile = profile,
                                    result = result,
                                    deviceRotationDeg = deviceRotationDeg
                                )
                            }
                        }

                        override fun onCaptureFailed(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            failure: CaptureFailure,
                        ) {
                            Log.w(TAG, "Burst frame capture failed: reason=${failure.reason}")
                        }
                    },
                    handler
                )
            } catch (e: Exception) {
                Log.e(TAG, "captureBurst threw", e)
                abortActiveBurst()
                listener.onBurstError("Burst capture failed: ${e.message}")
            }
        }
    }

    private fun onRawImageAvailable(reader: ImageReader) {
        val image: Image = try {
            reader.acquireNextImage() ?: return
        } catch (e: Exception) {
            Log.w(TAG, "acquireNextImage failed", e)
            return
        }

        try {
            if (!burstInProgress) return
            val plane = image.planes[0]
            val buffer = plane.buffer
            buffer.rewind()
            val meta = activeBurstMeta ?: return
            val profile = activeProfile ?: return

            if (activeBurstReceived == 0) {
                val handle = NativeIspBridge.beginBurst(
                    refRawDirect = buffer,
                    rowStrideBytes = plane.rowStride,
                    pixelStrideBytes = plane.pixelStride,
                    meta = meta,
                    mode = activeBurstMode,
                    profile = activeBurstColorProfile,
                )
                if (handle == 0L) {
                    abortActiveBurst()
                    listener.onBurstError("Native ISP failed to initialize burst.")
                    return
                }
                activeBurstHandle = handle
            } else {
                val ok = NativeIspBridge.addFrame(
                    handle = activeBurstHandle,
                    rawDirect = buffer,
                    rowStrideBytes = plane.rowStride,
                    pixelStrideBytes = plane.pixelStride,
                )
                if (!ok) {
                    Log.w(TAG, "addFrame returned false on frame $activeBurstReceived")
                }
            }

            activeBurstReceived += 1
            listener.onBurstProgress(activeBurstReceived, activeBurstExpected)

            if (activeBurstReceived >= activeBurstExpected) {
                val handle = activeBurstHandle
                val finishedMeta = meta
                val finishedMode = activeBurstMode
                val finishedColor = activeBurstColorProfile
                activeBurstHandle = 0L
                burstInProgress = false
                listener.onBurstReadyForFinish(
                    handle = handle,
                    meta = finishedMeta,
                    cameraProfile = profile,
                    colorProfile = finishedColor,
                    captureMode = finishedMode,
                )
            }
        } finally {
            // CRITICAL on 4 GB RAM: release Camera2 RAW buffer immediately!
            image.close()
        }
    }

    private fun applyBaseControls(
        builder: CaptureRequest.Builder,
        profile: CameraDeviceProfile,
        isBurst: Boolean,
        targetMode: CaptureMode,
    ) {
        builder.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)

        // Focus mode (Front camera on Redmi 17 is fixed-focus!).
        if (profile.hasAutoFocus) {
            val afMode = if (currentFocusMode == FocusModeOption.MACRO && profile.hasMacroFocus) {
                CameraMetadata.CONTROL_AF_MODE_MACRO
            } else {
                CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            }
            builder.set(CaptureRequest.CONTROL_AF_MODE, afMode)
        } else {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
        }

        // Flash mode (back camera only).
        val aeMode = if (profile.hasFlash) {
            when (currentFlashMode) {
                FlashMode.OFF -> CameraMetadata.CONTROL_AE_MODE_ON
                FlashMode.AUTO -> CameraMetadata.CONTROL_AE_MODE_ON_AUTO_FLASH
                FlashMode.ON -> CameraMetadata.CONTROL_AE_MODE_ON_ALWAYS_FLASH
            }
        } else {
            CameraMetadata.CONTROL_AE_MODE_ON
        }

        // Night mode: cap exposure time to prevent handheld motion blur without OIS!
        if (isBurst && targetMode == CaptureMode.NIGHT) {
            val prevResult = latestPreviewResult
            val expRange = profile.exposureRangeNs
            val isoRange = profile.isoRange
            val prevExp = prevResult?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_333_333L
            val prevIso = prevResult?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: 400
            val maxShutterNs = if (profile.isFront) 83_333_333L else 66_666_667L // 1/12s front, 1/15s back

            if (expRange != null && isoRange != null) {
                val targetExp = (prevExp * 2L).coerceIn(expRange.lower, minOf(expRange.upper, maxShutterNs))
                val neededIso = (prevIso.toDouble() * (prevExp * 2.0) / targetExp.toDouble()).roundToInt()
                val targetIso = neededIso.coerceIn(isoRange.lower, minOf(isoRange.upper, 3200))
                builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp)
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                return
            }
        }

        builder.set(CaptureRequest.CONTROL_AE_MODE, aeMode)
        if (isBurst) {
            // Lock AE & AWB across every frame in the burst to eliminate mid-burst exposure/WB drift seams.
            builder.set(CaptureRequest.CONTROL_AE_LOCK, true)
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, true)
        } else {
            builder.set(CaptureRequest.CONTROL_AE_LOCK, false)
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, false)
        }

        var evIdx = currentEvIndex
        if (isBurst && targetMode == CaptureMode.HDR_PLUS) {
            // Scene-adaptive HDR+ highlight protection:
            //   Bright daylight -> -1.0 EV (back) / -0.5 EV (front)
            //   Indoor / low-light -> -0.33 EV (back) / 0.0 EV (front) for clean shadow SNR & zero haze.
            val prev = latestPreviewResult
            val prevIso = prev?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: 200
            val prevExpNs = prev?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: 16_666_667L
            val isBrightDaylight = (prevIso < 250 && prevExpNs < 8_333_333L)
            val step = profile.aeCompStep.toFloat().coerceAtLeast(1f / 6f)
            val biasEv = when {
                profile.isFront && isBrightDaylight -> -0.5f
                profile.isFront -> 0.0f
                isBrightDaylight -> -1.0f
                else -> -0.33f
            }
            evIdx += (biasEv / step).roundToInt()
        }
        builder.set(
            CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
            evIdx.coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
        )
    }

    fun abortActiveBurst() {
        val handle = activeBurstHandle
        activeBurstHandle = 0L
        burstInProgress = false
        if (handle != 0L) {
            NativeIspBridge.abortBurst(handle)
        }
    }

    fun onTrimMemory() {
        backgroundHandler?.post {
            if (burstInProgress) {
                abortActiveBurst()
                listener.onBurstError("Capture cancelled to free memory.")
            }
        }
    }

    fun closeCamera() {
        abortActiveBurst()
        try {
            captureSession?.close()
        } catch (_: Exception) {
        }
        captureSession = null
        try {
            cameraDevice?.close()
        } catch (_: Exception) {
        }
        cameraDevice = null
        try {
            rawImageReader?.close()
        } catch (_: Exception) {
        }
        rawImageReader = null
        try {
            previewSurface?.release()
        } catch (_: Exception) {
        }
        previewSurface = null
        previewSurfaceTexture = null
    }

    private fun computeMeteringRect(
        activeArray: Rect,
        sensorOrientation: Int,
        normX: Float,
        normY: Float,
    ): Rect {
        val nx = normX.coerceIn(0f, 1f)
        val ny = normY.coerceIn(0f, 1f)
        val sx: Float
        val sy: Float
        when (sensorOrientation) {
            90 -> {
                sx = ny
                sy = 1f - nx
            }
            270 -> {
                sx = 1f - ny
                sy = nx
            }
            180 -> {
                sx = 1f - nx
                sy = 1f - ny
            }
            else -> {
                sx = nx
                sy = ny
            }
        }
        val cx = activeArray.left + (sx * activeArray.width()).roundToInt()
        val cy = activeArray.top + (sy * activeArray.height()).roundToInt()
        val halfW = (activeArray.width() * 0.08f).roundToInt()
        val halfH = (activeArray.height() * 0.08f).roundToInt()
        return Rect(
            (cx - halfW).coerceIn(activeArray.left, activeArray.right - 1),
            (cy - halfH).coerceIn(activeArray.top, activeArray.bottom - 1),
            (cx + halfW).coerceIn(activeArray.left + 1, activeArray.right),
            (cy + halfH).coerceIn(activeArray.top + 1, activeArray.bottom),
        )
    }

    companion object {
        private const val TAG = "Redmi17Cam"
    }
}

package com.takian.redmi17cam.camera

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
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
import com.takian.redmi17cam.processing.BurstSpoolQueue
import com.takian.redmi17cam.processing.SpooledFrame
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Dedicated Camera2 LEVEL_3 controller for Redmi 17 (RGGB back / BGGR front).
 *
 * v0.6.0 Background HDR+ upgrade:
 *  - Decouples RAW burst capture from native ISP alignment/merge/finish.
 *  - Streams each incoming RAW frame directly to app cache via FileChannel and immediately
 *    releases the shutter button (~0.4-1.0s) while BurstSpoolQueue + ProcessingForegroundService
 *    process queued bursts in the background with identical v0.5.0 image quality.
 */
class Camera2BurstController(
    context: Context,
    private val listener: Listener,
) {
    interface Listener {
        fun onCameraOpened(profile: CameraDeviceProfile)
        fun onBurstProgress(currentFrame: Int, totalFrames: Int)
        fun onBurstSpooled(
            jobId: String,
            dir: File,
            frames: List<SpooledFrame>,
            meta: FrameCaptureMeta,
            cameraProfile: CameraDeviceProfile,
            colorProfile: ColorProfile,
            captureMode: CaptureMode,
        )
        fun onBurstError(message: String)
        fun onError(message: String)
        fun onPreviewIsoUpdated(iso: Int) {}
    }

    private val appContext = context.applicationContext
    private val cameraManager = appContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val sensorManager = appContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val autoScene = AutoSceneController()
    private val motionSensor: Sensor? =
        sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
            ?: sensorManager?.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private var motionListenerRegistered: Boolean = false
    private val motionListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            val v = event.values
            if (v.size >= 3) {
                val mag = kotlin.math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                autoScene.recordMotionSample(System.currentTimeMillis(), mag)
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }
    @Volatile private var activeAutoPlan: AutoScenePlan = AutoScenePlan()
    @Volatile private var latestHistogramSample: PreviewHistogramSample? = null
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
    private var lastReportedIso: Int = 0
    private var lastIsoReportMs: Long = 0L
    private var currentEvIndex: Int = 0
    private var currentFlashMode: FlashMode = FlashMode.OFF
    private var currentFocusMode: FocusModeOption = FocusModeOption.AUTO
    private var currentZoomRatio: Float = 1.0f

    // Active spooled burst state (accessed on backgroundHandler thread).
    private var activeBurstJobId: String = ""
    private var activeBurstDir: File? = null
    private val activeBurstFrames = ArrayList<SpooledFrame>()
    private var activeBurstMeta: FrameCaptureMeta? = null
    private var activeBurstMode: CaptureMode = CaptureMode.HDR_PLUS
    private var activeBurstColorProfile: ColorProfile = ColorProfile.SIGNATURE
    private var activeBurstUseGpu: Boolean = true
    private var activeBurstAutoLighting: Boolean = true
    private var activeBurstHighlightGuard: Boolean = true
    private var activeBurstDetailPreset: Int = DetailPreset.BALANCED.id
    private var activeBurstZoomRatio: Float = 1.0f
    private var activeBurstRotationDeg: Int = 0
    private var activeBurstExpected: Int = 0
    private var activeBurstReceived: Int = 0
    private var activeBurstFailedCount: Int = 0
    private var burstInProgress: Boolean = false
    private val burstOrAfPending = AtomicBoolean(false)
    private var tapFocusActive: Boolean = false
    private var activeTapMetering: Array<MeteringRectangle>? = null
    private var tapFocusResetRunnable: Runnable? = null
    private var pendingAfRunnable: Runnable? = null
    // Flash AE precapture state machine (avoids accepting stale pre-trigger CONVERGED state!).
    private var flashPrecaptureActive: Boolean = false
    private var flashPrecaptureSawState: Boolean = false
    private var flashPrecaptureStartMs: Long = 0L
    private var flashPrecaptureDoneAction: (() -> Unit)? = null

    // MediaTek HAL clamping verification: detect if front manual shutter/ISO gets silently clamped.
    private var lastRequestedManualExpNs: Long = 0L
    private var lastRequestedManualIso: Int = 0
    @Volatile private var frontManualHalClamped: Boolean = false
    private var activeBurstClamped: Boolean = false

    // Watchdog prevents hanging forever if MediaTek HAL drops burst frames under backpressure.
    private var burstWatchdog: Runnable? = null

    // Capture results keyed by sensor timestamp so we attach accurate WB/CCM/LSC metadata.
    private val burstResultsByTimestamp = HashMap<Long, TotalCaptureResult>()
    private var bestBurstResult: TotalCaptureResult? = null

    fun currentProfile(): CameraDeviceProfile? = activeProfile

    fun buildDiagnosticsReport(): String {
        return CameraCharacteristicsHelper.buildDiagnosticsReport(
            cameraManager = cameraManager,
            activeCameraId = activeProfile?.cameraId,
            lastResult = latestPreviewResult,
        )
    }

    fun startThread() {
        if (backgroundThread != null) return
        backgroundThread = HandlerThread("Redmi17Cam2").also { it.start() }
        backgroundHandler = Handler(backgroundThread!!.looper)
        registerMotionSensor()
    }

    fun stopThread() {
        unregisterMotionSensor()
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
    private fun registerMotionSensor() {
        val sm = sensorManager ?: return
        val sensor = motionSensor ?: return
        if (motionListenerRegistered) return
        runCatching {
            motionListenerRegistered = sm.registerListener(
                motionListener,
                sensor,
                SensorManager.SENSOR_DELAY_UI,
            )
        }
    }

    private fun unregisterMotionSensor() {
        val sm = sensorManager ?: return
        if (!motionListenerRegistered) return
        runCatching { sm.unregisterListener(motionListener) }
        motionListenerRegistered = false
    }

    fun updatePreviewHistogram(sample: PreviewHistogramSample) {
        latestHistogramSample = sample
    }

    fun updatePreviewMotionMad(mad01: Float) {
        autoScene.recordPreviewMotion(System.currentTimeMillis(), mad01)
    }

    fun openCamera(surfaceTexture: SurfaceTexture, isFront: Boolean) {
        startThread()
        val handler = backgroundHandler ?: return
        val profile = cameras.firstOrNull { it.isFront == isFront } ?: cameras.firstOrNull()
        if (profile == null) {
            listener.onError("No Camera2 RAW_SENSOR camera found on this device.")
            return
        }

        closeCamera()
        // Reset per-session MediaTek HAL clamping state so a transient thermal/AE clamp doesn't stick forever.
        frontManualHalClamped = false
        lastRequestedManualExpNs = 0L
        lastRequestedManualIso = 0
        lastReportedIso = 0
        lastIsoReportMs = 0L
        activeProfile = profile
        previewSurfaceTexture = surfaceTexture
        surfaceTexture.setDefaultBufferSize(profile.previewSize.width, profile.previewSize.height)
        previewSurface = Surface(surfaceTexture)

        // maxImages = 4 gives slightly more headroom against MediaTek HAL frame drops while staying bounded.
        rawImageReader = ImageReader.newInstance(
            profile.rawSize.width,
            profile.rawSize.height,
            ImageFormat.RAW_SENSOR,
            4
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

    fun setZoomRatio(zoom: Float) {
        val profile = activeProfile ?: return
        currentZoomRatio = zoom.coerceIn(1.0f, profile.maxDigitalZoom)
        updateRepeatingPreview()
    }

    fun tapToFocus(normX: Float, normY: Float) {
        val handler = backgroundHandler ?: return
        handler.post {
            val camera = cameraDevice ?: return@post
            val session = captureSession ?: return@post
            val pSurface = previewSurface ?: return@post
            val profile = activeProfile ?: return@post
            if (!profile.hasAutoFocus || profile.maxAfRegions <= 0 || currentFocusMode == FocusModeOption.INFINITY) return@post

            val rect = computeMeteringRect(profile.activeArray, profile.sensorOrientation, normX, normY)
            val metering = arrayOf(MeteringRectangle(rect, MeteringRectangle.METERING_WEIGHT_MAX))
            tapFocusActive = true
            activeTapMetering = metering
            tapFocusResetRunnable?.let { handler.removeCallbacks(it) }

            try {
                // Keep the tapped AF/AE region active on the repeating preview request so focus doesn't revert immediately.
                val repeatBuilder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    addTarget(pSurface)
                    applyBaseControls(this, profile, isBurst = false, targetMode = CaptureMode.HDR_PLUS)
                    set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO)
                    set(CaptureRequest.CONTROL_AF_REGIONS, metering)
                    if (profile.maxAeRegions > 0) {
                        set(CaptureRequest.CONTROL_AE_REGIONS, metering)
                    }
                    set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
                }
                session.setRepeatingRequest(
                    repeatBuilder.build(),
                    object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            result: TotalCaptureResult,
                        ) {
                            latestPreviewResult = result
                            maybeNotifyPreviewIso(result)
                        }
                    },
                    handler
                )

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

                // Automatically unlock and return to continuous center/face AF after 4.5s so focus never stays stuck.
                val resetTask = Runnable {
                    resetTapFocusLocked()
                }
                tapFocusResetRunnable = resetTask
                handler.postDelayed(resetTask, TAP_FOCUS_RESET_MS)
            } catch (e: Exception) {
                Log.w(TAG, "tapToFocus failed", e)
                resetTapFocusLocked()
            }
        }
    }

    private fun resetTapFocusLocked() {
        tapFocusResetRunnable = null
        if (!tapFocusActive) return
        tapFocusActive = false
        activeTapMetering = null
        val camera = cameraDevice ?: return
        val session = captureSession ?: return
        val pSurface = previewSurface ?: return
        val profile = activeProfile ?: return
        val handler = backgroundHandler ?: return
        runCatching {
            val cancelBuilder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(pSurface)
                applyBaseControls(this, profile, isBurst = false, targetMode = CaptureMode.HDR_PLUS)
                set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_CANCEL)
            }
            session.capture(cancelBuilder.build(), null, handler)
        }
        updateRepeatingPreview()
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
                        maybeNotifyPreviewIso(result)
                        if (flashPrecaptureActive) {
                            onFlashPrecaptureResultLocked(result)
                        }
                    }
                },
                handler
            )
        } catch (e: Exception) {
            Log.w(TAG, "updateRepeatingPreview failed", e)
        }
    }

    private fun maybeNotifyPreviewIso(result: TotalCaptureResult) {
        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return
        val now = android.os.SystemClock.uptimeMillis()
        val crossedHigh = (iso > 2400) != (lastReportedIso > 2400)
        if (crossedHigh || now - lastIsoReportMs >= 500L) {
            lastReportedIso = iso
            lastIsoReportMs = now
            listener.onPreviewIsoUpdated(iso)
        }
    }

    private fun shouldNightFallbackToInfinity(
        targetMode: CaptureMode,
        profile: CameraDeviceProfile,
        prevResult: TotalCaptureResult?,
    ): Boolean {
        if (targetMode != CaptureMode.NIGHT || !profile.hasAutoFocus || currentFocusMode != FocusModeOption.AUTO) {
            return false
        }
        val res = prevResult ?: return false
        val afState = res.get(CaptureResult.CONTROL_AF_STATE)
        val prevIso = res.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
        val afHunted = (afState == CameraMetadata.CONTROL_AF_STATE_PASSIVE_UNFOCUSED ||
            afState == CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED)
        return afHunted && prevIso >= 3200
    }

    private fun resetWatchdog() {
        val handler = backgroundHandler ?: return
        burstWatchdog?.let { handler.removeCallbacks(it) }
        val r = Runnable {
            if (!burstInProgress) return@Runnable
            if (activeBurstFrames.isNotEmpty()) {
                Log.w(TAG, "Burst watchdog finalizing early with ${activeBurstFrames.size}/$activeBurstExpected spooled frames (failed=$activeBurstFailedCount)")
                finalizeBurstDispatch()
            } else {
                Log.w(TAG, "Burst watchdog aborting (no frames received)")
                abortActiveBurst()
                listener.onBurstError("Burst capture timed out. Please try again.")
            }
        }
        burstWatchdog = r
        handler.postDelayed(r, BURST_WATCHDOG_MS)
    }

    private fun cancelWatchdog() {
        burstWatchdog?.let { backgroundHandler?.removeCallbacks(it) }
        burstWatchdog = null
    }

    @Volatile private var latestPreviewCenterLuma: Float = -1f

    fun updatePreviewCenterLuma(luma01: Float) {
        latestPreviewCenterLuma = luma01.coerceIn(0f, 1f)
    }

    fun captureBurst(
        mode: CaptureMode,
        colorProfile: ColorProfile,
        useGpuFinish: Boolean,
        autoLighting: Boolean,
        highlightGuard: Boolean,
        detailPreset: Int,
        zoomRatio: Float,
        frameCountOverride: Int,
        deviceRotationDeg: Int,
    ) {
        val handler = backgroundHandler ?: return
        // Reject overlapping shutter taps immediately at the session layer.
        if (!burstOrAfPending.compareAndSet(false, true)) return

        handler.post {
            if (burstInProgress) {
                burstOrAfPending.set(false)
                return@post
            }
            val profile = activeProfile
            if (profile == null || cameraDevice == null || captureSession == null || rawImageReader?.surface == null) {
                burstOrAfPending.set(false)
                return@post
            }

            if (!BurstSpoolQueue.hasEnoughSpace(appContext)) {
                burstOrAfPending.set(false)
                listener.onBurstError("Not enough storage space to queue burst.")
                return@post
            }

            val startBurstNow = {
                startBurstLocked(
                    mode = mode,
                    colorProfile = colorProfile,
                    useGpuFinish = useGpuFinish,
                    autoLighting = autoLighting,
                    highlightGuard = highlightGuard,
                    detailPreset = detailPreset,
                    zoomRatio = zoomRatio,
                    frameCountOverride = frameCountOverride,
                    deviceRotationDeg = deviceRotationDeg,
                )
            }

            val flashRequested = profile.hasFlash && currentFlashMode != FlashMode.OFF
            val triggerFlashPrecaptureThenBurst = {
                if (flashRequested) {
                    val cam = cameraDevice
                    val sess = captureSession
                    val pSurf = previewSurface
                    if (cam != null && sess != null && pSurf != null) {
                        flashPrecaptureActive = true
                        flashPrecaptureSawState = false
                        flashPrecaptureStartMs = System.currentTimeMillis()
                        flashPrecaptureDoneAction = startBurstNow

                        runCatching {
                            val preBuilder = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                addTarget(pSurf)
                                applyBaseControls(this, profile, isBurst = false, targetMode = mode)
                                set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_START)
                            }
                            sess.capture(
                                preBuilder.build(),
                                object : CameraCaptureSession.CaptureCallback() {
                                    override fun onCaptureCompleted(
                                        session: CameraCaptureSession,
                                        request: CaptureRequest,
                                        result: TotalCaptureResult,
                                    ) {
                                        latestPreviewResult = result
                                        maybeNotifyPreviewIso(result)
                                        if (flashPrecaptureActive) {
                                            val aeState = result.get(CaptureResult.CONTROL_AE_STATE)
                                            if (aeState == CameraMetadata.CONTROL_AE_STATE_PRECAPTURE) {
                                                flashPrecaptureSawState = true
                                            }
                                            onFlashPrecaptureResultLocked(result)
                                        }
                                    }

                                    override fun onCaptureFailed(
                                        session: CameraCaptureSession,
                                        request: CaptureRequest,
                                        failure: CaptureFailure,
                                    ) {
                                        finishFlashPrecaptureLocked()
                                    }
                                },
                                handler,
                            )
                        }.onFailure {
                            finishFlashPrecaptureLocked()
                        }

                        val timeoutTask = Runnable {
                            if (flashPrecaptureActive) {
                                Log.w(TAG, "Flash AE precapture timed out (sawPrecapture=$flashPrecaptureSawState); proceeding")
                                finishFlashPrecaptureLocked()
                            }
                        }
                        pendingAfRunnable = timeoutTask
                        handler.postDelayed(timeoutTask, FLASH_PRECAPTURE_TIMEOUT_MS)
                    } else {
                        startBurstNow()
                    }
                } else {
                    startBurstNow()
                }
            }

            // Wait briefly (max 350ms) for AF lock/settle, then run flash AE precapture if needed.
            // Skip waiting when locked, at optical infinity (∞), or on dark-Night AF-hunt infinity fallback.
            val skipAfWait = currentFocusMode == FocusModeOption.LOCK ||
                currentFocusMode == FocusModeOption.INFINITY ||
                shouldNightFallbackToInfinity(mode, profile, latestPreviewResult)
            if (profile.hasAutoFocus && !skipAfWait && !isAfSettled(latestPreviewResult)) {
                val deadlineMs = System.currentTimeMillis() + AF_SETTLE_TIMEOUT_MS
                val poll = object : Runnable {
                    override fun run() {
                        if (!burstOrAfPending.get()) {
                            pendingAfRunnable = null
                            return
                        }
                        if (isAfSettled(latestPreviewResult) || System.currentTimeMillis() >= deadlineMs) {
                            pendingAfRunnable = null
                            triggerFlashPrecaptureThenBurst()
                        } else {
                            handler.postDelayed(this, 35L)
                        }
                    }
                }
                pendingAfRunnable = poll
                handler.postDelayed(poll, 35L)
            } else {
                triggerFlashPrecaptureThenBurst()
            }
        }
    }

    private fun computeNightMainExposure(profile: CameraDeviceProfile): Pair<Long, Int>? {
        val expRange = profile.exposureRangeNs ?: return null
        val isoRange = profile.isoRange ?: return null
        val prevResult = latestPreviewResult
        val prevExp = prevResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_333_333L
        val prevIso = prevResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 800
        val maxShutterNs = 100_000_000L // 100ms = clean 10ms multiple for 50 Hz anti-banding
        val maxIso = if (profile.isFront) 4800 else 4000
        val boostMul = AutoSceneController.computeNightBoostMultiplier(latestHistogramSample, prevIso)

        val targetTotal = prevExp.toDouble() * boostMul * prevIso.toDouble()
        val rawTargetExp = (prevExp.toDouble() * boostMul).toLong()
            .coerceIn(expRange.lower, minOf(expRange.upper, maxShutterNs))
        val targetExp = if (rawTargetExp >= 20_000_000L) {
            ((rawTargetExp / 10_000_000L) * 10_000_000L).coerceAtLeast(expRange.lower)
        } else {
            rawTargetExp
        }
        val neededIso = (targetTotal / targetExp.toDouble()).roundToInt()
        val targetIso = neededIso.coerceIn(isoRange.lower, minOf(isoRange.upper, maxIso))
        return targetExp to targetIso
    }

    private fun onFlashPrecaptureResultLocked(result: TotalCaptureResult) {
        if (!flashPrecaptureActive || !burstOrAfPending.get()) return
        val aeState = result.get(CaptureResult.CONTROL_AE_STATE) ?: return
        if (aeState == CameraMetadata.CONTROL_AE_STATE_PRECAPTURE) {
            flashPrecaptureSawState = true
            return
        }
        val elapsedMs = System.currentTimeMillis() - flashPrecaptureStartMs
        // Require seeing PRECAPTURE first (or waiting 250ms grace for HALs that skip reporting PRECAPTURE),
        // so stale pre-trigger CONVERGED never starts the flash capture prematurely!
        val readyAfterPrecapture = flashPrecaptureSawState &&
            (aeState == CameraMetadata.CONTROL_AE_STATE_CONVERGED ||
                aeState == CameraMetadata.CONTROL_AE_STATE_FLASH_REQUIRED ||
                aeState == CameraMetadata.CONTROL_AE_STATE_LOCKED)
        val readyAfterGrace = !flashPrecaptureSawState && elapsedMs >= FLASH_PRECAPTURE_GRACE_MS &&
            (aeState == CameraMetadata.CONTROL_AE_STATE_CONVERGED ||
                aeState == CameraMetadata.CONTROL_AE_STATE_FLASH_REQUIRED)
        if (readyAfterPrecapture || readyAfterGrace) {
            finishFlashPrecaptureLocked()
        }
    }

    private fun finishFlashPrecaptureLocked() {
        if (!flashPrecaptureActive) return
        flashPrecaptureActive = false
        flashPrecaptureSawState = false
        pendingAfRunnable?.let { backgroundHandler?.removeCallbacks(it) }
        pendingAfRunnable = null
        val action = flashPrecaptureDoneAction
        flashPrecaptureDoneAction = null
        action?.invoke()
    }

    private fun isAfSettled(result: TotalCaptureResult?): Boolean {
        val state = result?.get(CaptureResult.CONTROL_AF_STATE) ?: return true
        return state == CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED ||
            state == CameraMetadata.CONTROL_AF_STATE_PASSIVE_FOCUSED ||
            state == CameraMetadata.CONTROL_AF_STATE_INACTIVE ||
            state == CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
    }

    private fun startBurstLocked(
        mode: CaptureMode,
        colorProfile: ColorProfile,
        useGpuFinish: Boolean,
        autoLighting: Boolean,
        highlightGuard: Boolean,
        detailPreset: Int,
        zoomRatio: Float,
        frameCountOverride: Int,
        deviceRotationDeg: Int,
    ) {
        val handler = backgroundHandler ?: run {
            burstOrAfPending.set(false)
            return
        }
        val camera = cameraDevice ?: run {
            burstOrAfPending.set(false)
            return
        }
        val session = captureSession ?: run {
            burstOrAfPending.set(false)
            return
        }
        val rSurface = rawImageReader?.surface ?: run {
            burstOrAfPending.set(false)
            return
        }
        val profile = activeProfile ?: run {
            burstOrAfPending.set(false)
            return
        }

        val prev = latestPreviewResult
        val prevIso = prev?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 200
        val prevExpNs = prev?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 16_666_667L
        val isBrightDaylight = (prevIso < 200 && prevExpNs < 8_333_333L)
        val previewFaces = prev?.get(CaptureResult.STATISTICS_FACES)
        val bestFace = previewFaces?.maxByOrNull { it.score }
        val faceAreaFrac = if (bestFace?.bounds != null) {
            val aw = profile.activeArray.width().coerceAtLeast(1).toFloat()
            val ah = profile.activeArray.height().coerceAtLeast(1).toFloat()
            (bestFace.bounds.width().toFloat() * bestFace.bounds.height().toFloat()) / (aw * ah)
        } else {
            0f
        }
        autoScene.updateFaceState(bestFace != null, faceAreaFrac)
        val plan = autoScene.buildPlan(
            isFront = profile.isFront,
            manualEvIndex = currentEvIndex,
            isManualNight = (mode == CaptureMode.NIGHT),
            hasMotionSensor = (motionSensor != null),
            nowMs = System.currentTimeMillis(),
            histogram = latestHistogramSample,
            faceCount = previewFaces?.size ?: 0,
            previewIso = prevIso,
            previewExpNs = prevExpNs,
        )
        activeAutoPlan = plan

        val motionFrameAdjust = when {
            plan.burstFrameDelta > 0 -> plan.burstFrameDelta
            motionSensor != null && !plan.isSteady && mode == CaptureMode.HDR_PLUS -> -2
            else -> 0
        }
        val flashRequestedForBurst = profile.hasFlash && currentFlashMode != FlashMode.OFF
        val numFrames = when {
            flashRequestedForBurst -> 1 // Single metered flash frame after AE precapture
            frameCountOverride in 2..12 -> frameCountOverride
            mode == CaptureMode.HDR_PLUS && isBrightDaylight -> 4 // High SNR in daylight -> 33% faster!
            profile.isFront -> (mode.defaultFrontFrames + motionFrameAdjust).coerceIn(3, 8)
            else -> (mode.defaultBackFrames + motionFrameAdjust).coerceIn(4, 10)
        }

        val jobId = "b_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(6)}"
        val jobDir = File(BurstSpoolQueue.spoolRoot(appContext), jobId)
        if (!jobDir.mkdirs()) {
            burstOrAfPending.set(false)
            listener.onBurstError("Failed to create burst spool directory.")
            return
        }

        burstResultsByTimestamp.clear()
        bestBurstResult = null
        activeBurstJobId = jobId
        activeBurstDir = jobDir
        activeBurstFrames.clear()
        activeBurstMode = mode
        activeBurstColorProfile = colorProfile
        activeBurstUseGpu = useGpuFinish
        activeBurstAutoLighting = autoLighting
        activeBurstHighlightGuard = highlightGuard
        activeBurstDetailPreset = detailPreset
        activeBurstZoomRatio = zoomRatio.coerceIn(1.0f, profile.maxDigitalZoom)
        activeBurstRotationDeg = deviceRotationDeg
        activeBurstExpected = numFrames
        activeBurstReceived = 0
        activeBurstFailedCount = 0
        activeBurstClamped = false
        activeBurstMeta = CameraCharacteristicsHelper.buildFrameMeta(
            profile = profile,
            result = latestPreviewResult,
            deviceRotationDeg = deviceRotationDeg,
            useGpuFinish = useGpuFinish,
            autoLighting = autoLighting,
            highlightGuard = highlightGuard,
            detailPreset = detailPreset,
            zoomRatio = activeBurstZoomRatio,
        )
        burstInProgress = true
        listener.onBurstProgress(0, numFrames)
        resetWatchdog()

        try {
            val requests = ArrayList<CaptureRequest>(numFrames)
            val prevExpHdr = latestPreviewResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
            val prevIsoHdr = latestPreviewResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
            val flashRequested = profile.hasFlash && currentFlashMode != FlashMode.OFF
            val nightMainExp = if (mode == CaptureMode.NIGHT && !flashRequested) computeNightMainExposure(profile) else null
            val frontClipPct = latestHistogramSample?.clippedPct ?: 0f
            val wantFrontBracket = profile.isFront && frontClipPct.isFinite() && frontClipPct > 1.5f
            val wantUnderexpBracket = (mode == CaptureMode.HDR_PLUS && (!profile.isFront || wantFrontBracket) &&
                !flashRequested && currentEvIndex == 0 && numFrames >= 5 &&
                prevExpHdr > 0L && prevIsoHdr > 0 && profile.exposureRangeNs != null)
            val wantNightShortBracket = (mode == CaptureMode.NIGHT && !flashRequested &&
                numFrames >= 5 && nightMainExp != null && profile.exposureRangeNs != null && profile.isoRange != null)
            for (i in 0 until numFrames) {
                val isBracketFrame = wantUnderexpBracket && (i == numFrames - 1)
                val isNightShortFrame = wantNightShortBracket && (i >= numFrames - 2)
                val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(rSurface)
                    applyBaseControls(this, profile, isBurst = true, targetMode = mode)
                    set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
                    set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
                    if (isBracketFrame) {
                        val expRange = profile.exposureRangeNs!!
                        val bracketExp = (prevExpHdr / 2L).coerceIn(expRange.lower, expRange.upper) // -1.0 EV highlight frame
                        set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, bracketExp)
                        set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(bracketExp + 2_000_000L, 33_333_333L))
                        set(CaptureRequest.SENSOR_SENSITIVITY, prevIsoHdr)
                    } else if (isNightShortFrame) {
                        val expRange = profile.exposureRangeNs!!
                        val isoRange = profile.isoRange!!
                        val (mainExpNs, mainIso) = nightMainExp!!
                        // Compute 1/4x and 1/6x directly from MAIN Night burst (exp * ISO), NOT preview!
                        // Guarantees total ratio stays strictly within the 6.5x float HDR merger limit.
                        val div = if (i == numFrames - 1) 6.0 else 4.0
                        val targetShortTotal = (mainExpNs.toDouble() * mainIso.toDouble()) / div
                        val rawShortExp = (mainExpNs.toDouble() / div).toLong()
                            .coerceIn(expRange.lower, expRange.upper)
                        val shortExp = if (rawShortExp >= 20_000_000L) {
                            ((rawShortExp / 10_000_000L) * 10_000_000L).coerceAtLeast(expRange.lower)
                        } else {
                            rawShortExp
                        }
                        val shortIso = (targetShortTotal / shortExp.toDouble())
                            .roundToInt()
                            .coerceIn(isoRange.lower, isoRange.upper)
                        set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, shortExp)
                        set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(shortExp + 2_000_000L, 33_333_333L))
                        set(CaptureRequest.SENSOR_SENSITIVITY, shortIso)
                    }
                    if (mode == CaptureMode.HDR_PLUS && profile.supportsZsl && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        set(CaptureRequest.CONTROL_ENABLE_ZSL, true)
                    }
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
                        val ts = result.get(CaptureResult.SENSOR_TIMESTAMP)
                        if (ts != null) {
                            burstResultsByTimestamp[ts] = result
                        }
                        // Verify actual CaptureResult against requested manual exposure (defeat MediaTek silent clamping).
                        if (profile.isFront && lastRequestedManualExpNs > 0L) {
                            val actualExp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                            val actualIso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
                            val expClamped = actualExp > 0L && actualExp < (lastRequestedManualExpNs * 0.72).toLong()
                            val isoClamped = actualIso > 0 && actualIso < (lastRequestedManualIso * 0.72).toInt()
                            if (expClamped || isoClamped) {
                                frontManualHalClamped = true
                                activeBurstClamped = true
                                Log.w(TAG, "Front HAL silently clamped manual AE: req=${lastRequestedManualExpNs/1_000_000}ms/ISO$lastRequestedManualIso got=${actualExp/1_000_000}ms/ISO$actualIso — falling back to AE_ON+maxEV")
                            }
                            lastRequestedManualExpNs = 0L
                            lastRequestedManualIso = 0
                        }
                        if (bestBurstResult == null) {
                            bestBurstResult = result
                        }
                        if (activeBurstMeta?.captureResult == null) {
                            activeBurstMeta = CameraCharacteristicsHelper.buildFrameMeta(
                                profile = profile,
                                result = result,
                                deviceRotationDeg = deviceRotationDeg,
                                useGpuFinish = useGpuFinish,
                                autoLighting = autoLighting,
                                highlightGuard = highlightGuard,
                                detailPreset = detailPreset,
                                zoomRatio = activeBurstZoomRatio,
                            )
                        }
                    }

                    override fun onCaptureFailed(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        failure: CaptureFailure,
                    ) {
                        Log.w(TAG, "Burst frame capture failed: reason=${failure.reason}")
                        if (!burstInProgress) return
                        activeBurstFailedCount += 1
                        checkBurstCompletion()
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

    private fun checkBurstCompletion() {
        if (!burstInProgress) return
        if (activeBurstReceived + activeBurstFailedCount >= activeBurstExpected) {
            if (activeBurstFrames.isNotEmpty()) {
                finalizeBurstDispatch()
            } else {
                abortActiveBurst()
                listener.onBurstError("All burst frames failed to capture.")
            }
        }
    }

    private fun finalizeBurstDispatch() {
        val profile = activeProfile ?: return
        val dir = activeBurstDir ?: return
        // Backfill per-frame TotalCaptureResult by exact SENSOR_TIMESTAMP so lucky-frame metadata matches!
        val frames = activeBurstFrames.map { f ->
            val matched = burstResultsByTimestamp[f.timestampNs] ?: f.captureResult
            val fIso = matched?.get(CaptureResult.SENSOR_SENSITIVITY) ?: f.iso
            val fExpNs = matched?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: f.exposureTimeNs
            if (matched !== f.captureResult || fIso != f.iso || fExpNs != f.exposureTimeNs) {
                f.copy(captureResult = matched, iso = fIso, exposureTimeNs = fExpNs)
            } else {
                f
            }
        }
        val chosenResult = frames.firstOrNull { it.captureResult != null }?.captureResult
            ?: bestBurstResult
            ?: burstResultsByTimestamp.values.firstOrNull()
            ?: latestPreviewResult
        val baseMeta = CameraCharacteristicsHelper.buildFrameMeta(
            profile = profile,
            result = chosenResult,
            deviceRotationDeg = activeBurstRotationDeg,
            useGpuFinish = activeBurstUseGpu,
            autoLighting = activeBurstAutoLighting,
            highlightGuard = activeBurstHighlightGuard,
            detailPreset = activeBurstDetailPreset,
            zoomRatio = activeBurstZoomRatio,
        )
        val actualTelemetry = AutoSceneController.patchTelemetryActuals(
            telemetry = activeAutoPlan.telemetryAscii,
            actualIso = chosenResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: baseMeta.iso,
            actualExpNs = chosenResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: baseMeta.exposureTimeNs,
            clamped = activeBurstClamped,
            refIdx = 0,
        )
        val finishedMeta = baseMeta.copy(
            naturalBlend = activeAutoPlan.naturalBlend,
            dehazeBlackShift = activeAutoPlan.dehazeBlackShift,
            telemetryComment = actualTelemetry,
        )
        val jobId = activeBurstJobId
        val finishedMode = activeBurstMode
        val finishedColor = activeBurstColorProfile

        cancelWatchdog()
        burstResultsByTimestamp.clear()
        bestBurstResult = null
        activeBurstFrames.clear()
        activeBurstDir = null
        activeBurstJobId = ""
        burstInProgress = false
        burstOrAfPending.set(false)

        listener.onBurstSpooled(
            jobId = jobId,
            dir = dir,
            frames = frames,
            meta = finishedMeta,
            cameraProfile = profile,
            colorProfile = finishedColor,
            captureMode = finishedMode,
        )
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
            val dir = activeBurstDir ?: return
            resetWatchdog()

            val plane = image.planes[0]
            val buffer = plane.buffer
            buffer.rewind()
            val byteSize = buffer.remaining()
            val frameIdx = activeBurstFrames.size
            val outFile = File(dir, "frame_%02d.raw".format(frameIdx))

            // Score sharpness inline while RAW buffer is hot in RAM (<2ms), cutting flash reads ~50%!
            val inlineSharp = activeProfile?.let { prof ->
                if (buffer.isDirect) {
                    val m = activeBurstMeta
                    val s = com.takian.redmi17cam.processing.NativeIspBridge.computeSharpness(
                        rawDirect = buffer,
                        rowStrideBytes = plane.rowStride,
                        pixelStrideBytes = plane.pixelStride,
                        width = prof.rawSize.width,
                        height = prof.rawSize.height,
                        hasFace = m?.hasFace ?: false,
                        faceRect = m?.faceRect,
                    )
                    buffer.rewind()
                    s
                } else {
                    -1f
                }
            } ?: -1f

            val writtenOk = try {
                FileOutputStream(outFile).use { fos ->
                    val ch = fos.channel
                    while (buffer.hasRemaining()) {
                        ch.write(buffer)
                    }
                }
                true
            } catch (e: Exception) {
                Log.w(TAG, "Failed spooling RAW frame $frameIdx", e)
                false
            }

            val ts = image.timestamp
            val matchedResult = burstResultsByTimestamp[ts]
            if (matchedResult != null) {
                bestBurstResult = bestBurstResult ?: matchedResult
            }

            if (writtenOk) {
                activeBurstFrames += SpooledFrame(
                    file = outFile,
                    rowStride = plane.rowStride,
                    pixelStride = plane.pixelStride,
                    byteSize = byteSize,
                    timestampNs = ts,
                    captureResult = matchedResult,
                    sharpnessScore = inlineSharp,
                )
            } else {
                activeBurstFailedCount += 1
            }

            activeBurstReceived += if (writtenOk) 1 else 0
            listener.onBurstProgress(activeBurstReceived, activeBurstExpected)
            checkBurstCompletion()
        } finally {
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
        if (profile.faceDetectMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF) {
            builder.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, profile.faceDetectMode)
        }
        if (profile.supportsLscMap) {
            builder.set(
                CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON
            )
        }

        // Keep tapped AF/AE metering active on burst requests while tapFocusActive is set.
        val tapMeter = activeTapMetering
        if (tapFocusActive && tapMeter != null) {
            if (profile.hasAutoFocus && profile.maxAfRegions > 0) {
                builder.set(CaptureRequest.CONTROL_AF_REGIONS, tapMeter)
            }
            if (profile.maxAeRegions > 0) {
                builder.set(CaptureRequest.CONTROL_AE_REGIONS, tapMeter)
            }
        }

        // Face-weighted AF/AE metering: feed primary detected face rect into CONTROL_AE_REGIONS
        // (and rear CONTROL_AF_REGIONS so AF locks onto eyes instead of background walls).
        var appliedFaceAf = false
        if (!tapFocusActive) {
            val faces = latestPreviewResult?.get(CaptureResult.STATISTICS_FACES)
            val bestFace = faces?.maxByOrNull { it.score }
            val bounds = bestFace?.bounds
            if (bounds != null && bounds.width() > 20 && bounds.height() > 20) {
                val arr = profile.activeArray
                val clamped = Rect(
                    bounds.left.coerceIn(arr.left, arr.right - 1),
                    bounds.top.coerceIn(arr.top, arr.bottom - 1),
                    bounds.right.coerceIn(arr.left + 1, arr.right),
                    bounds.bottom.coerceIn(arr.top + 1, arr.bottom),
                )
                if (clamped.width() > 16 && clamped.height() > 16) {
                    val faceMeter = arrayOf(MeteringRectangle(clamped, MeteringRectangle.METERING_WEIGHT_MAX))
                    if (profile.maxAeRegions > 0) {
                        builder.set(CaptureRequest.CONTROL_AE_REGIONS, faceMeter)
                    }
                    if (AutoSceneFlags.ENABLE_REAR_FACE_AF && profile.hasAutoFocus && profile.maxAfRegions > 0) {
                        builder.set(CaptureRequest.CONTROL_AF_REGIONS, faceMeter)
                        appliedFaceAf = true
                    }
                }
            }
        }

        // Default center 40% AF region when no tap-to-focus or face AF is active (avoids close bottom-edge lock).
        if (!tapFocusActive && !appliedFaceAf && profile.hasAutoFocus && profile.maxAfRegions > 0) {
            val arr = profile.activeArray
            val halfW = (arr.width() * 0.20f).roundToInt()
            val halfH = (arr.height() * 0.20f).roundToInt()
            val cx = arr.centerX()
            val cy = arr.centerY()
            val centerAf = Rect(
                (cx - halfW).coerceIn(arr.left, arr.right - 1),
                (cy - halfH).coerceIn(arr.top, arr.bottom - 1),
                (cx + halfW).coerceIn(arr.left + 1, arr.right),
                (cy + halfH).coerceIn(arr.top + 1, arr.bottom),
            )
            builder.set(
                CaptureRequest.CONTROL_AF_REGIONS,
                arrayOf(MeteringRectangle(centerAf, MeteringRectangle.METERING_WEIGHT_MAX))
            )
        }

        // Digital zoom on preview (API 30+ CONTROL_ZOOM_RATIO, fallback SCALER_CROP_REGION).
        if (!isBurst && currentZoomRatio > 1.01f) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, currentZoomRatio.coerceIn(1.0f, profile.maxDigitalZoom))
            } else {
                val arr = profile.activeArray
                val cw = (arr.width() / currentZoomRatio).roundToInt().coerceIn(16, arr.width())
                val ch = (arr.height() / currentZoomRatio).roundToInt().coerceIn(16, arr.height())
                val x0 = arr.left + (arr.width() - cw) / 2
                val y0 = arr.top + (arr.height() - ch) / 2
                builder.set(CaptureRequest.SCALER_CROP_REGION, Rect(x0, y0, x0 + cw, y0 + ch))
            }
        } else if (!isBurst && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
        }

        // Focus mode (Front camera on Redmi 17 is fixed-focus!).
        if (profile.hasAutoFocus) {
            if (currentFocusMode == FocusModeOption.INFINITY ||
                (isBurst && shouldNightFallbackToInfinity(targetMode, profile, latestPreviewResult))
            ) {
                // Optical infinity lock (0.0 diopters) — defeats dark-alley contrast/PD AF hunting in Night mode.
                builder.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, 0.0f)
            } else {
                val afMode = when (currentFocusMode) {
                    FocusModeOption.MACRO -> if (profile.hasMacroFocus) CameraMetadata.CONTROL_AF_MODE_MACRO else CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                    FocusModeOption.LOCK -> CameraMetadata.CONTROL_AF_MODE_AUTO
                    FocusModeOption.INFINITY -> CameraMetadata.CONTROL_AF_MODE_OFF
                    FocusModeOption.AUTO -> CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                }
                builder.set(CaptureRequest.CONTROL_AF_MODE, afMode)
            }
        } else {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
        }

        // Flash mode (back camera only). When flash is AUTO/ON, skip manual CONTROL_AE_MODE_OFF
        // overrides below so Camera2 HAL can actually fire the flash and meter properly.
        val flashRequested = profile.hasFlash && currentFlashMode != FlashMode.OFF
        val aeMode = if (profile.hasFlash) {
            when (currentFlashMode) {
                FlashMode.OFF -> CameraMetadata.CONTROL_AE_MODE_ON
                FlashMode.AUTO -> CameraMetadata.CONTROL_AE_MODE_ON_AUTO_FLASH
                FlashMode.ON -> CameraMetadata.CONTROL_AE_MODE_ON_ALWAYS_FLASH
            }
        } else {
            CameraMetadata.CONTROL_AE_MODE_ON
        }

        // Night mode: highlight-aware boost (1.2x-1.6x on lit urban streets; 2.5x-3.5x on pitch-dark scenes),
        // snapped strictly to clean 10ms multiples (max 100ms) for 50 Hz LED/streetlamp anti-banding.
        if (isBurst && targetMode == CaptureMode.NIGHT && !flashRequested) {
            val nightMain = computeNightMainExposure(profile)
            if (nightMain != null) {
                val (targetExp, targetIso) = nightMain
                builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp)
                builder.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(targetExp + 2_000_000L, 33_333_333L))
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                return
            }
        }

        // Rear camera motion-aware shutter priority: evaluated BEFORE Auto-Night so moving/talking
        // portraits never drop into 80ms slow shutter. Snap to clean 10ms multiples (10ms or 20ms)
        // for 50 Hz LED anti-banding instead of 1/60s (16.7ms).
        if (isBurst && targetMode == CaptureMode.HDR_PLUS && !profile.isFront && currentEvIndex == 0 && !flashRequested) {
            val prevResult = latestPreviewResult
            val faces = prevResult?.get(CaptureResult.STATISTICS_FACES)
            val hasFace = faces != null && faces.isNotEmpty()
            val prevExp = prevResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
            val prevIso = prevResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
            val expRange = profile.exposureRangeNs
            val isoRange = profile.isoRange
            val faceMotionCap = hasFace && prevExp > 20_000_000L && prevIso in 50..1600
            val subjectMotionCap = activeAutoPlan.isSubjectMoving && prevExp > 20_000_000L && prevIso in 50..1600
            val unsteadyCap = motionSensor != null && !activeAutoPlan.isSteady && prevExp > 20_000_000L && prevIso in 50..1600
            if ((faceMotionCap || subjectMotionCap || unsteadyCap) && expRange != null && isoRange != null) {
                val desiredExpNs = if ((hasFace || activeAutoPlan.isSubjectMoving) && prevIso <= 600) 10_000_000L else 20_000_000L
                val targetExp = desiredExpNs.coerceIn(expRange.lower, expRange.upper)
                val baseBiasEv = computeHdrBaseBiasEv(
                    isFront = profile.isFront,
                    prevIso = prevIso,
                    prevExpNs = prevExp,
                    frontManualHalClamped = frontManualHalClamped,
                )
                val totalEv = (baseBiasEv + activeAutoPlan.highlightEvBias).coerceIn(-2.0f, 2.0f)
                val evScale = Math.pow(2.0, totalEv.toDouble())
                val targetIso = ((prevExp.toDouble() * prevIso.toDouble() * evScale) / targetExp.toDouble())
                    .roundToInt()
                    .coerceIn(isoRange.lower, minOf(isoRange.upper, 3200))
                builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp)
                builder.set(CaptureRequest.SENSOR_FRAME_DURATION, 33_333_333L)
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                return
            }
        }

        // Auto-Night steady-hand 50 Hz-safe shutter (60ms front / 80ms rear) routed through HAL clamp check.
        // Uses exposure-preserving EV math (NEVER blind *1.8 boost!) and honors both baseBiasEv and highlightEvBias
        // so longer shutter cleanly lowers ISO instead of blowing out indoor walls and clocks.
        if (isBurst && targetMode == CaptureMode.HDR_PLUS && currentEvIndex == 0 && !flashRequested &&
            activeAutoPlan.autoNightShutterMs > 0 && !(profile.isFront && frontManualHalClamped)
        ) {
            val prevResult = latestPreviewResult
            val expRange = profile.exposureRangeNs
            val isoRange = profile.isoRange
            val prevExp = prevResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
            val prevIso = prevResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
            if (expRange != null && isoRange != null && prevExp > 0L && prevIso > 0) {
                val baseBiasEv = computeHdrBaseBiasEv(
                    isFront = profile.isFront,
                    prevIso = prevIso,
                    prevExpNs = prevExp,
                    frontManualHalClamped = frontManualHalClamped,
                )
                val totalEv = (baseBiasEv + activeAutoPlan.highlightEvBias).coerceIn(-2.0f, 2.0f)
                val evScale = Math.pow(2.0, totalEv.toDouble())
                val targetExp = (activeAutoPlan.autoNightShutterMs.toLong() * 1_000_000L)
                    .coerceIn(expRange.lower, expRange.upper)
                val targetIso = ((prevExp.toDouble() * prevIso.toDouble() * evScale) / targetExp.toDouble())
                    .roundToInt()
                    .coerceIn(isoRange.lower, minOf(isoRange.upper, if (profile.isFront) 4800 else 4000))
                if (profile.isFront) {
                    lastRequestedManualExpNs = targetExp
                    lastRequestedManualIso = targetIso
                }
                builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp)
                builder.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(targetExp + 2_000_000L, 33_333_333L))
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                return
            }
        }

        // Front camera HDR+ low-light override: MediaTek AE caps shutter around ~1/30s in dim backlit
        // rooms, leaving faces ~1 EV darker than Stock. Smoothly lerp boost (1.0x -> 2.25x across ISO 350..900)
        // and snap manual shutter to 10ms multiples (max 60ms when steady, 20ms when unsteady) for 50 Hz anti-banding.
        // If MediaTek HAL previously clamped manual exposure, skip to AE_ON + max EV compensation fallback below.
        if (isBurst && targetMode == CaptureMode.HDR_PLUS && profile.isFront && currentEvIndex == 0 &&
            !flashRequested && !frontManualHalClamped
        ) {
            val prevResult = latestPreviewResult
            val expRange = profile.exposureRangeNs
            val isoRange = profile.isoRange
            val prevExp = prevResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
            val prevIso = prevResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
            val isoT = ((prevIso.toFloat() - 350f) / 550f).coerceIn(0f, 1f)
            val expT = ((prevExp.toFloat() - 18_000_000f) / 14_000_000f).coerceIn(0f, 1f)
            // Combine center/face luma with global ISO so bright backlit windows never fool the trigger.
            val lumaT = if (latestPreviewCenterLuma in 0f..1f) {
                ((0.46f - latestPreviewCenterLuma) / 0.28f).coerceIn(0f, 1f)
            } else {
                0f
            }
            val dimT = maxOf(isoT, lumaT, (isoT * 0.6f + expT * 0.4f).coerceIn(0f, 1f))
            if (dimT > 0.12f && expRange != null && isoRange != null && prevExp > 0L && prevIso > 0) {
                val steadyAllowed = (motionSensor == null) || activeAutoPlan.isSteady
                val maxShutterNs = if (steadyAllowed) 60_000_000L else 20_000_000L // 10ms multiples for 50 Hz
                val maxIso = 4800
                val boostMul = 1.0 + 1.25 * dimT.toDouble() // smooth ramp 1.0x -> 2.25x (~+1.17 EV max)
                // Always honor AutoScene highlight EV guard (when clipPct > 1.5%) on front manual path too.
                val highlightScale = if (activeAutoPlan.highlightEvBias < 0f) {
                    Math.pow(2.0, activeAutoPlan.highlightEvBias.toDouble())
                } else {
                    1.0
                }
                val targetTotal = prevExp.toDouble() * boostMul * highlightScale * prevIso.toDouble()
                val rawTargetExp = (prevExp.toDouble() * boostMul).toLong()
                    .coerceIn(expRange.lower, minOf(expRange.upper, maxShutterNs))
                // Snap shutter >= 20ms down to nearest 10ms multiple for 50 Hz LED/fluorescent anti-banding.
                val targetExp = if (rawTargetExp >= 20_000_000L) {
                    ((rawTargetExp / 10_000_000L) * 10_000_000L).coerceAtLeast(expRange.lower)
                } else {
                    rawTargetExp
                }
                val neededIso = (targetTotal / targetExp.toDouble()).roundToInt()
                val targetIso = neededIso.coerceIn(isoRange.lower, minOf(isoRange.upper, maxIso))
                lastRequestedManualExpNs = targetExp
                lastRequestedManualIso = targetIso
                builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp)
                builder.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(targetExp + 2_000_000L, 33_333_333L))
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                return
            }
        }

        builder.set(CaptureRequest.CONTROL_AE_MODE, aeMode)
        builder.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CameraMetadata.CONTROL_AE_ANTIBANDING_MODE_50HZ)
        if (isBurst) {
            builder.set(CaptureRequest.CONTROL_AE_LOCK, true)
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, true)
        } else {
            builder.set(CaptureRequest.CONTROL_AE_LOCK, false)
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, false)
        }

        var evIdx = currentEvIndex
        if (isBurst && targetMode == CaptureMode.HDR_PLUS) {
            val prev = latestPreviewResult
            val prevIso = prev?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 200
            val prevExpNs = prev?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 16_666_667L
            val step = profile.aeCompStep.toFloat().coerceAtLeast(1f / 6f)
            val baseBiasEv = computeHdrBaseBiasEv(
                isFront = profile.isFront,
                prevIso = prevIso,
                prevExpNs = prevExpNs,
                frontManualHalClamped = frontManualHalClamped,
            )
            val autoEvDelta = if (currentEvIndex == 0) activeAutoPlan.highlightEvBias else 0f
            val biasEv = (baseBiasEv + autoEvDelta).coerceIn(-2.0f, 2.0f)
            evIdx += (biasEv / step).roundToInt()
        }
        builder.set(
            CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
            evIdx.coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
        )
    }

    fun abortActiveBurst() {
        cancelWatchdog()
        pendingAfRunnable?.let { backgroundHandler?.removeCallbacks(it) }
        pendingAfRunnable = null
        flashPrecaptureActive = false
        flashPrecaptureSawState = false
        flashPrecaptureDoneAction = null
        burstResultsByTimestamp.clear()
        bestBurstResult = null
        val dir = activeBurstDir
        activeBurstDir = null
        activeBurstJobId = ""
        activeBurstFrames.clear()
        burstInProgress = false
        burstOrAfPending.set(false)
        if (dir != null) {
            runCatching { dir.deleteRecursively() }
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
        tapFocusResetRunnable?.let { backgroundHandler?.removeCallbacks(it) }
        tapFocusResetRunnable = null
        tapFocusActive = false
        activeTapMetering = null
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
        private const val BURST_WATCHDOG_MS = 2500L
        private const val AF_SETTLE_TIMEOUT_MS = 350L
        private const val FLASH_PRECAPTURE_GRACE_MS = 250L
        private const val FLASH_PRECAPTURE_TIMEOUT_MS = 950L
        private const val TAP_FOCUS_RESET_MS = 4500L

        fun computeHdrBaseBiasEv(
            isFront: Boolean,
            prevIso: Int,
            prevExpNs: Long,
            frontManualHalClamped: Boolean,
        ): Float {
            val isBrightDaylight = (prevIso < 250 && prevExpNs < 8_333_333L)
            val isDimFront = isFront && (prevIso >= 250 || prevExpNs >= 16_000_000L)
            return when {
                isFront && isBrightDaylight -> -0.5f
                isFront && frontManualHalClamped && isDimFront -> 1.67f // HAL clamp fallback: +1.67 EV
                isDimFront -> 0.67f
                isFront -> 0.25f
                isBrightDaylight -> -1.0f
                else -> -0.33f
            }
        }
    }
}

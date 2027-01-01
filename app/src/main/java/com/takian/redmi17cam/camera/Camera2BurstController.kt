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
import com.takian.redmi17cam.processing.NativeIspBridge
import java.nio.ByteBuffer
import kotlin.math.roundToInt

/**
 * Dedicated Camera2 LEVEL_3 controller for Redmi 17 (RGGB back / BGGR front).
 *
 * v0.4.0 flagship upgrades:
 *  - Fixes the "Aligning 8/10" hang: tracks failed HAL frames + 2.5s watchdog that auto-finalizes
 *    the burst with the good frames already received instead of blocking forever.
 *  - OIS-free sharpest-frame reference selection: compares frame 0 vs frame 1 Laplacian variance
 *    and picks the sharper frame as the HDR+ reference before freeing the temporary buffer.
 *  - Calibrated Night exposure: up to 1/8s (back) / 1/10s (front) with full ISO 4000/4800 headroom.
 *  - ZSL (CONTROL_ENABLE_ZSL) on HDR+ bursts when supported.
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
    private var activeBurstColorProfile: ColorProfile = ColorProfile.SIGNATURE
    private var activeBurstUseGpu: Boolean = true
    private var activeBurstRotationDeg: Int = 0
    private var activeBurstExpected: Int = 0
    private var activeBurstReceived: Int = 0
    private var activeBurstFailedCount: Int = 0
    private var burstInProgress: Boolean = false

    // Watchdog prevents hanging forever if MediaTek HAL drops burst frames under backpressure.
    private var burstWatchdog: Runnable? = null

    // Sharpest-frame reference selection (buffers frame 0 briefly to compare against frame 1).
    private val burstResultsByTimestamp = HashMap<Long, TotalCaptureResult>()
    private var pendingRefBuf: ByteBuffer? = null
    private var pendingRefTs: Long = -1L
    private var pendingRefRowStride: Int = 0
    private var pendingRefPixelStride: Int = 0
    private var pendingRefSharpness: Float = 0f
    private var pendingRefResult: TotalCaptureResult? = null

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

    private fun resetWatchdog() {
        val handler = backgroundHandler ?: return
        burstWatchdog?.let { handler.removeCallbacks(it) }
        val r = Runnable {
            if (!burstInProgress) return@Runnable
            if (activeBurstHandle == 0L && pendingRefBuf != null) {
                Log.w(TAG, "Burst watchdog fired while waiting on frame 1; starting with frame 0")
                startBurstWithSinglePendingRef()
            }
            if (activeBurstHandle != 0L && activeBurstReceived >= 1) {
                Log.w(TAG, "Burst watchdog finalizing early with $activeBurstReceived/$activeBurstExpected frames (failed=$activeBurstFailedCount)")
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

    fun captureBurst(
        mode: CaptureMode,
        colorProfile: ColorProfile,
        useGpuFinish: Boolean,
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

            clearPendingRef()
            burstResultsByTimestamp.clear()
            activeBurstHandle = 0L
            activeBurstMode = mode
            activeBurstColorProfile = colorProfile
            activeBurstUseGpu = useGpuFinish
            activeBurstRotationDeg = deviceRotationDeg
            activeBurstExpected = numFrames
            activeBurstReceived = 0
            activeBurstFailedCount = 0
            activeBurstMeta = CameraCharacteristicsHelper.buildFrameMeta(
                profile = profile,
                result = latestPreviewResult,
                deviceRotationDeg = deviceRotationDeg,
                useGpuFinish = useGpuFinish,
            )
            burstInProgress = true
            listener.onBurstProgress(0, numFrames)
            resetWatchdog()

            try {
                val requests = ArrayList<CaptureRequest>(numFrames)
                for (i in 0 until numFrames) {
                    val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                        addTarget(rSurface)
                        applyBaseControls(this, profile, isBurst = true, targetMode = mode)
                        set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
                        set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
                        // Enable ZSL on HDR+ bursts when supported (leaves manual Night mode untouched).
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
                                if (pendingRefBuf != null && ts == pendingRefTs) {
                                    pendingRefResult = result
                                } else if (activeBurstHandle == 0L) {
                                    burstResultsByTimestamp[ts] = result
                                }
                            }
                            if (activeBurstMeta?.captureResult == null) {
                                activeBurstMeta = CameraCharacteristicsHelper.buildFrameMeta(
                                    profile = profile,
                                    result = result,
                                    deviceRotationDeg = deviceRotationDeg,
                                    useGpuFinish = useGpuFinish,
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
    }

    private fun clearPendingRef() {
        pendingRefBuf = null
        pendingRefTs = -1L
        pendingRefRowStride = 0
        pendingRefPixelStride = 0
        pendingRefSharpness = 0f
        pendingRefResult = null
    }

    private fun startBurstWithSinglePendingRef() {
        val refBuf = pendingRefBuf ?: return
        val rowStride = pendingRefRowStride
        val pixelStride = pendingRefPixelStride
        val chosenResult = pendingRefResult ?: burstResultsByTimestamp.values.firstOrNull() ?: latestPreviewResult
        val profile = activeProfile ?: run {
            clearPendingRef()
            return
        }
        clearPendingRef()
        burstResultsByTimestamp.clear()

        val meta = CameraCharacteristicsHelper.buildFrameMeta(
            profile = profile,
            result = chosenResult,
            deviceRotationDeg = activeBurstRotationDeg,
            useGpuFinish = activeBurstUseGpu,
        )
        activeBurstMeta = meta
        refBuf.rewind()
        val handle = NativeIspBridge.beginBurst(
            refRawDirect = refBuf,
            rowStrideBytes = rowStride,
            pixelStrideBytes = pixelStride,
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
        activeBurstReceived = 1
        listener.onBurstProgress(activeBurstReceived, activeBurstExpected)
    }

    private fun checkBurstCompletion() {
        if (!burstInProgress) return
        if (activeBurstReceived + activeBurstFailedCount >= activeBurstExpected) {
            if (activeBurstHandle == 0L && pendingRefBuf != null) {
                startBurstWithSinglePendingRef()
            }
            if (activeBurstHandle != 0L && activeBurstReceived >= 1) {
                finalizeBurstDispatch()
            } else {
                abortActiveBurst()
                listener.onBurstError("All burst frames failed to capture.")
            }
        }
    }

    private fun finalizeBurstDispatch() {
        val profile = activeProfile ?: return
        val handle = activeBurstHandle
        val finishedMeta = activeBurstMeta ?: return
        val finishedMode = activeBurstMode
        val finishedColor = activeBurstColorProfile
        cancelWatchdog()
        clearPendingRef()
        burstResultsByTimestamp.clear()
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

    private fun onRawImageAvailable(reader: ImageReader) {
        val image: Image = try {
            reader.acquireNextImage() ?: return
        } catch (e: Exception) {
            Log.w(TAG, "acquireNextImage failed", e)
            return
        }

        try {
            if (!burstInProgress) return
            resetWatchdog()

            val plane = image.planes[0]
            val buffer = plane.buffer
            buffer.rewind()
            val profile = activeProfile ?: return
            val ts = image.timestamp

            // Frame 0: copy once, score Laplacian sharpness, wait for frame 1 to pick sharper reference!
            if (activeBurstHandle == 0L && pendingRefBuf == null) {
                val sharpness = NativeIspBridge.computeSharpness(
                    rawDirect = buffer,
                    rowStrideBytes = plane.rowStride,
                    pixelStrideBytes = plane.pixelStride,
                    width = profile.rawSize.width,
                    height = profile.rawSize.height,
                )
                buffer.rewind()
                val copy = ByteBuffer.allocateDirect(buffer.remaining())
                copy.put(buffer)
                copy.flip()
                pendingRefBuf = copy
                pendingRefTs = ts
                pendingRefRowStride = plane.rowStride
                pendingRefPixelStride = plane.pixelStride
                pendingRefSharpness = sharpness
                pendingRefResult = burstResultsByTimestamp.remove(ts)
                activeBurstReceived = 1
                listener.onBurstProgress(1, activeBurstExpected)
                return
            }

            // Frame 1: compare sharpness against frame 0 and pick the SHARPER one as HDR+ reference!
            if (activeBurstHandle == 0L && pendingRefBuf != null) {
                val buf0 = pendingRefBuf!!
                val rs0 = pendingRefRowStride
                val ps0 = pendingRefPixelStride
                val sharp0 = pendingRefSharpness
                val res0 = pendingRefResult
                val res1 = burstResultsByTimestamp.remove(ts)
                clearPendingRef()

                val sharp1 = NativeIspBridge.computeSharpness(
                    rawDirect = buffer,
                    rowStrideBytes = plane.rowStride,
                    pixelStrideBytes = plane.pixelStride,
                    width = profile.rawSize.width,
                    height = profile.rawSize.height,
                )
                buffer.rewind()
                val useFrame1AsRef = (sharp1 > sharp0 * 1.05f)
                val chosenResult = (if (useFrame1AsRef) res1 else res0)
                    ?: res0 ?: res1 ?: burstResultsByTimestamp.values.firstOrNull() ?: latestPreviewResult
                burstResultsByTimestamp.clear()

                val meta = CameraCharacteristicsHelper.buildFrameMeta(
                    profile = profile,
                    result = chosenResult,
                    deviceRotationDeg = activeBurstRotationDeg,
                    useGpuFinish = activeBurstUseGpu,
                )
                activeBurstMeta = meta
                Log.i(TAG, "Sharpest ref picked frame ${if (useFrame1AsRef) 1 else 0} (s0=%.1f, s1=%.1f)".format(sharp0, sharp1))

                buf0.rewind()
                val handle = if (useFrame1AsRef) {
                    NativeIspBridge.beginBurst(buffer, plane.rowStride, plane.pixelStride, meta, activeBurstMode, activeBurstColorProfile)
                } else {
                    NativeIspBridge.beginBurst(buf0, rs0, ps0, meta, activeBurstMode, activeBurstColorProfile)
                }
                if (handle == 0L) {
                    abortActiveBurst()
                    listener.onBurstError("Native ISP failed to initialize burst.")
                    return
                }
                activeBurstHandle = handle

                // Immediately merge the other frame and drop buf0 right after this block exits.
                val ok = if (useFrame1AsRef) {
                    buf0.rewind()
                    NativeIspBridge.addFrame(handle, buf0, rs0, ps0)
                } else {
                    buffer.rewind()
                    NativeIspBridge.addFrame(handle, buffer, plane.rowStride, plane.pixelStride)
                }
                if (!ok) Log.w(TAG, "addFrame returned false on frame 1")

                activeBurstReceived = 2
                listener.onBurstProgress(activeBurstReceived, activeBurstExpected)
                checkBurstCompletion()
                return
            }

            // Subsequent frames (2..N)
            val ok = NativeIspBridge.addFrame(
                handle = activeBurstHandle,
                rawDirect = buffer,
                rowStrideBytes = plane.rowStride,
                pixelStrideBytes = plane.pixelStride,
            )
            if (!ok) {
                Log.w(TAG, "addFrame returned false on frame $activeBurstReceived")
            }

            activeBurstReceived += 1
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
        if (profile.supportsLscMap) {
            builder.set(
                CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON
            )
        }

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

        // Night mode: push up to 1/8s (back) / 1/10s (front) & full hardware ISO 4000/4800
        // (fixes pitch-dark Night shot 112630 where prevExp*2 only gave +1 EV!).
        if (isBurst && targetMode == CaptureMode.NIGHT) {
            val prevResult = latestPreviewResult
            val expRange = profile.exposureRangeNs
            val isoRange = profile.isoRange
            val prevExp = prevResult?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_333_333L
            val prevIso = prevResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 800
            val maxShutterNs = if (profile.isFront) 100_000_000L else 125_000_000L
            val maxIso = if (profile.isFront) 4800 else 4000
            val boostMul = if (prevIso >= 800) 3.5 else 2.5

            if (expRange != null && isoRange != null) {
                val targetTotal = prevExp.toDouble() * boostMul * prevIso.toDouble()
                val targetExp = (prevExp.toDouble() * boostMul).toLong()
                    .coerceIn(expRange.lower, minOf(expRange.upper, maxShutterNs))
                val neededIso = (targetTotal / targetExp.toDouble()).roundToInt()
                val targetIso = neededIso.coerceIn(isoRange.lower, minOf(isoRange.upper, maxIso))
                builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp)
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                return
            }
        }

        builder.set(CaptureRequest.CONTROL_AE_MODE, aeMode)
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
        cancelWatchdog()
        clearPendingRef()
        burstResultsByTimestamp.clear()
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
        private const val BURST_WATCHDOG_MS = 2500L
    }
}

package com.takian.redmi17cam.processing

import android.content.Context
import android.net.Uri
import android.util.Log
import android.hardware.camera2.TotalCaptureResult
import com.takian.redmi17cam.camera.CameraCharacteristicsHelper
import com.takian.redmi17cam.camera.CameraDeviceProfile
import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.FrameCaptureMeta
import com.takian.redmi17cam.camera.IspStats
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.util.Properties
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

data class SpooledFrame(
    val file: File,
    val rowStride: Int,
    val pixelStride: Int,
    val byteSize: Int,
    val timestampNs: Long = 0L,
    val captureResult: TotalCaptureResult? = null,
    val iso: Int = 0,
    val exposureTimeNs: Long = 0L,
    val sharpnessScore: Float = -1f,
)

data class SpooledBurstJob(
    val id: String,
    val dir: File,
    val frames: List<SpooledFrame>,
    val meta: FrameCaptureMeta,
    val cameraProfile: CameraDeviceProfile,
    val colorProfile: ColorProfile,
    val captureMode: CaptureMode,
    val ultraHdrEnabled: Boolean,
    val saveDngEnabled: Boolean,
    val mirrorSelfie: Boolean = true,
    val attempts: Int = 0,
)

data class ProcessingQueueState(
    val pendingCount: Int = 0,
    val activeLabel: String = "",
    val lastSavedUri: Uri? = null,
    val lastStats: IspStats? = null,
    val lastStatus: String = "",
    val lastError: String? = null,
)

/**
 * Single-worker background HDR+ processing queue backed by cacheDir disk spooling.
 *
 * Keeps peak RAM flat (~200-240 MiB) on the Redmi 17 (4 GB RAM) even when the user snaps
 * several bursts back-to-back, because only the single active job is aligned/merged/finished
 * at any moment while queued bursts wait cleanly on disk.
 */
object BurstSpoolQueue {
    private const val TAG = "BurstSpoolQueue"
    private const val SPOOL_ROOT_NAME = "burst_spool"
    private const val JOB_META_FILE = "job_meta.properties"
    private const val MIN_FREE_BYTES_FOR_SPOOL = 220L * 1024L * 1024L
    const val MAX_QUEUED_JOBS = 2 // Strict bound for 4 GB RAM stability
    private const val ORPHAN_STALE_MS = 24L * 60L * 60L * 1000L // 24h retention for unprocessed spools
    private const val MAX_JOB_ATTEMPTS = 2 // Prevent poison-pill OOM crash loops across launches

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "Redmi17HdrWorker").apply { priority = Thread.NORM_PRIORITY - 1 }
    }
    private val queue = ConcurrentLinkedQueue<SpooledBurstJob>()
    private val isWorkerRunning = java.util.concurrent.atomic.AtomicBoolean(false)
    private val totalPending = AtomicInteger(0)

    private val _state = MutableStateFlow(ProcessingQueueState())
    val state: StateFlow<ProcessingQueueState> = _state.asStateFlow()

    fun spoolRoot(context: Context): File =
        File(context.cacheDir, SPOOL_ROOT_NAME).apply { if (!exists()) mkdirs() }

    fun isQueueFull(): Boolean = totalPending.get() >= MAX_QUEUED_JOBS

    fun hasEnoughSpace(context: Context): Boolean =
        spoolRoot(context).usableSpace > MIN_FREE_BYTES_FOR_SPOOL

    fun cleanupOrphans(context: Context, availableCameras: List<CameraDeviceProfile> = emptyList()) {
        val root = File(context.cacheDir, SPOOL_ROOT_NAME)
        if (!root.exists()) return
        val now = System.currentTimeMillis()
        root.listFiles()?.forEach { child ->
            if (!child.isDirectory) {
                runCatching { child.delete() }
                return@forEach
            }
            val refFrame = File(child, "frame_00.raw")
            val metaFile = File(child, JOB_META_FILE)
            val hasValidRef = refFrame.exists() && refFrame.length() > 0L
            val ageMs = now - child.lastModified()
            if (!hasValidRef || ageMs > ORPHAN_STALE_MS) {
                Log.i(TAG, "Cleaning stale/partial spool ${child.name} (hasRef=$hasValidRef, ageMin=${ageMs / 60_000L})")
                runCatching { child.deleteRecursively() }
                return@forEach
            }
            if (availableCameras.isNotEmpty() && metaFile.exists()) {
                val restored = loadPersistedJob(child, availableCameras)
                if (restored != null && restored.attempts < MAX_JOB_ATTEMPTS) {
                    Log.i(TAG, "Resuming interrupted RAW spool ${restored.id} (attempt ${restored.attempts + 1}/$MAX_JOB_ATTEMPTS, ${restored.frames.size} frames)")
                    enqueueInternal(context, restored, persistMeta = false)
                } else if (restored != null) {
                    Log.w(TAG, "Dropping poisoned spool ${restored.id} after ${restored.attempts} failed attempts")
                    runCatching { child.deleteRecursively() }
                } else {
                    Log.w(TAG, "Deleting unreadable orphan spool ${child.name}")
                    runCatching { child.deleteRecursively() }
                }
            } else if (!metaFile.exists()) {
                Log.i(TAG, "Deleting legacy spool without metadata ${child.name}")
                runCatching { child.deleteRecursively() }
            }
        }
    }

    fun enqueue(context: Context, job: SpooledBurstJob) {
        enqueueInternal(context, job, persistMeta = true)
    }

    private fun enqueueInternal(context: Context, job: SpooledBurstJob, persistMeta: Boolean) {
        val appCtx = context.applicationContext
        if (totalPending.get() >= MAX_QUEUED_JOBS) {
            // UI shutter is already disabled when full; reject race safely without deleting an earlier shot.
            Log.w(TAG, "Queue full ($MAX_QUEUED_JOBS); rejecting incoming burst to avoid losing earlier waiting shot")
            if (persistMeta) {
                runCatching { job.dir.deleteRecursively() }
            }
            _state.update { it.copy(lastError = "Queue full — wait for current shot to finish.") }
            return
        }
        if (persistMeta) {
            persistJobMeta(job)
        }
        queue.add(job)
        val count = totalPending.incrementAndGet()
        _state.update {
            it.copy(
                pendingCount = count,
                activeLabel = if (it.activeLabel.isEmpty()) job.colorProfile.label else it.activeLabel,
                lastError = null,
            )
        }
        ProcessingForegroundService.startOrUpdate(appCtx, count)
        startWorkerIfNeeded(appCtx)
    }

    private fun persistJobMeta(job: SpooledBurstJob) {
        runCatching {
            val m = job.meta
            val p = Properties()
            p["id"] = job.id
            p["cameraId"] = job.cameraProfile.cameraId
            p["captureMode"] = job.captureMode.name
            p["colorProfile"] = job.colorProfile.name
            p["ultraHdr"] = job.ultraHdrEnabled.toString()
            p["saveDng"] = job.saveDngEnabled.toString()
            p["mirrorSelfie"] = job.mirrorSelfie.toString()
            p["attempts"] = job.attempts.toString()
            p["width"] = m.width.toString()
            p["height"] = m.height.toString()
            p["cfaPattern"] = m.cfaPattern.toString()
            p["whiteLevel"] = m.whiteLevel.toString()
            p["blackLevel"] = m.blackLevel.joinToString(",")
            p["wbGains"] = m.wbGains.joinToString(",")
            p["ccm"] = m.ccm.joinToString(",")
            p["noiseProfile"] = m.noiseProfile.joinToString(",")
            p["noiseFromHal"] = m.noiseFromHal.toString()
            p["lscRows"] = m.lscRows.toString()
            p["lscCols"] = m.lscCols.toString()
            m.lscGains?.let { p["lscGains"] = it.joinToString(",") }
            p["iso"] = m.iso.toString()
            p["exposureTimeNs"] = m.exposureTimeNs.toString()
            p["rotationDeg"] = m.rotationDeg.toString()
            p["isFront"] = m.isFront.toString()
            p["useGpuFinish"] = m.useGpuFinish.toString()
            p["autoLighting"] = m.autoLighting.toString()
            p["highlightGuard"] = m.highlightGuard.toString()
            p["detailPreset"] = m.detailPreset.toString()
            p["zoomRatio"] = m.zoomRatio.toString()
            p["hasFace"] = m.hasFace.toString()
            p["faceRect"] = m.faceRect.joinToString(",")
            p["naturalBlend"] = m.naturalBlend.toString()
            p["dehazeBlackShift"] = m.dehazeBlackShift.toString()
            p["telemetryComment"] = m.telemetryComment
            p["focalLengthMm"] = m.focalLengthMm.toString()
            p["apertureFNumber"] = m.apertureFNumber.toString()
            p["frameCount"] = job.frames.size.toString()
            job.frames.forEachIndexed { idx, f ->
                p["f_${idx}_name"] = f.file.name
                p["f_${idx}_rowStride"] = f.rowStride.toString()
                p["f_${idx}_pixelStride"] = f.pixelStride.toString()
                p["f_${idx}_byteSize"] = f.byteSize.toString()
                p["f_${idx}_ts"] = f.timestampNs.toString()
                val fIso = f.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: f.iso
                val fExpNs = f.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: f.exposureTimeNs
                p["f_${idx}_iso"] = fIso.toString()
                p["f_${idx}_expNs"] = fExpNs.toString()
                p["f_${idx}_sharp"] = f.sharpnessScore.toString()
            }
            val metaFile = File(job.dir, JOB_META_FILE)
            val tmpFile = File(job.dir, "$JOB_META_FILE.tmp")
            FileOutputStream(tmpFile).use { fos ->
                p.store(fos, "Redmi17Cam spool metadata")
                fos.flush()
                runCatching { fos.fd.sync() }
            }
            if (!tmpFile.renameTo(metaFile)) {
                tmpFile.copyTo(metaFile, overwrite = true)
                tmpFile.delete()
            }
        }.onFailure { e ->
            Log.w(TAG, "Failed persisting spool metadata for ${job.id}", e)
        }
    }

    private fun loadPersistedJob(dir: File, availableCameras: List<CameraDeviceProfile>): SpooledBurstJob? {
        return runCatching {
            val metaFile = File(dir, JOB_META_FILE)
            val p = Properties()
            FileInputStream(metaFile).use { p.load(it) }
            val cameraId = p.getProperty("cameraId") ?: return null
            val profile = availableCameras.firstOrNull { it.cameraId == cameraId } ?: return null
            val frameCount = p.getProperty("frameCount")?.toIntOrNull() ?: return null
            if (frameCount <= 0) return null
            val frames = ArrayList<SpooledFrame>(frameCount)
            for (i in 0 until frameCount) {
                val fName = p.getProperty("f_${i}_name") ?: return null
                val f = File(dir, fName)
                val expected = p.getProperty("f_${i}_byteSize")?.toIntOrNull() ?: return null
                if (!f.exists() || f.length().toInt() != expected) return null
                frames += SpooledFrame(
                    file = f,
                    rowStride = p.getProperty("f_${i}_rowStride")?.toIntOrNull() ?: return null,
                    pixelStride = p.getProperty("f_${i}_pixelStride")?.toIntOrNull() ?: return null,
                    byteSize = expected,
                    timestampNs = p.getProperty("f_${i}_ts")?.toLongOrNull() ?: 0L,
                    captureResult = null,
                    iso = p.getProperty("f_${i}_iso")?.toIntOrNull() ?: 0,
                    exposureTimeNs = p.getProperty("f_${i}_expNs")?.toLongOrNull() ?: 0L,
                    sharpnessScore = p.getProperty("f_${i}_sharp")?.toFloatOrNull() ?: -1f,
                )
            }
            fun floats(key: String): FloatArray? {
                val s = p.getProperty(key) ?: return null
                if (s.isBlank()) return null
                return s.split(",").map { it.toFloat() }.toFloatArray()
            }
            val meta = FrameCaptureMeta(
                width = p.getProperty("width")!!.toInt(),
                height = p.getProperty("height")!!.toInt(),
                cfaPattern = p.getProperty("cfaPattern")!!.toInt(),
                blackLevel = floats("blackLevel") ?: return null,
                whiteLevel = p.getProperty("whiteLevel")!!.toFloat(),
                wbGains = floats("wbGains") ?: return null,
                ccm = floats("ccm") ?: return null,
                noiseProfile = floats("noiseProfile") ?: FloatArray(8),
                noiseFromHal = p.getProperty("noiseFromHal")?.toBooleanStrictOrNull() ?: false,
                lscGains = floats("lscGains"),
                lscRows = p.getProperty("lscRows")?.toIntOrNull() ?: 0,
                lscCols = p.getProperty("lscCols")?.toIntOrNull() ?: 0,
                iso = p.getProperty("iso")!!.toInt(),
                exposureTimeNs = p.getProperty("exposureTimeNs")!!.toLong(),
                rotationDeg = p.getProperty("rotationDeg")!!.toInt(),
                isFront = p.getProperty("isFront")!!.toBooleanStrictOrNull() ?: profile.isFront,
                useGpuFinish = p.getProperty("useGpuFinish")?.toBooleanStrictOrNull() ?: true,
                autoLighting = p.getProperty("autoLighting")?.toBooleanStrictOrNull() ?: true,
                highlightGuard = p.getProperty("highlightGuard")?.toBooleanStrictOrNull() ?: true,
                detailPreset = p.getProperty("detailPreset")?.toIntOrNull() ?: 1,
                zoomRatio = p.getProperty("zoomRatio")?.toFloatOrNull() ?: 1.0f,
                hasFace = p.getProperty("hasFace")?.toBooleanStrictOrNull() ?: false,
                faceRect = floats("faceRect") ?: FloatArray(4),
                naturalBlend = p.getProperty("naturalBlend")?.toFloatOrNull() ?: 0f,
                dehazeBlackShift = p.getProperty("dehazeBlackShift")?.toFloatOrNull() ?: 0f,
                telemetryComment = p.getProperty("telemetryComment") ?: "",
                focalLengthMm = p.getProperty("focalLengthMm")?.toFloatOrNull() ?: profile.focalLengthMm,
                apertureFNumber = p.getProperty("apertureFNumber")?.toFloatOrNull() ?: profile.apertureFNumber,
                captureResult = null,
            )
            SpooledBurstJob(
                id = p.getProperty("id") ?: dir.name,
                dir = dir,
                frames = frames,
                meta = meta,
                cameraProfile = profile,
                colorProfile = ColorProfile.valueOf(p.getProperty("colorProfile") ?: ColorProfile.SIGNATURE.name),
                captureMode = CaptureMode.valueOf(p.getProperty("captureMode") ?: CaptureMode.HDR_PLUS.name),
                ultraHdrEnabled = p.getProperty("ultraHdr")?.toBooleanStrictOrNull() ?: false,
                saveDngEnabled = p.getProperty("saveDng")?.toBooleanStrictOrNull() ?: false,
                mirrorSelfie = p.getProperty("mirrorSelfie")?.toBooleanStrictOrNull() ?: true,
                attempts = p.getProperty("attempts")?.toIntOrNull() ?: 0,
            )
        }.onFailure { e ->
            Log.w(TAG, "Failed loading persisted spool ${dir.name}", e)
        }.getOrNull()
    }

    fun clearLastError() {
        _state.update { it.copy(lastError = null) }
    }

    private fun startWorkerIfNeeded(appCtx: Context) {
        if (!isWorkerRunning.compareAndSet(false, true)) return
        executor.execute {
            val processor = PhotoProcessor(appCtx)
            try {
                while (true) {
                    val job = queue.poll() ?: break
                    _state.update {
                        it.copy(
                            pendingCount = totalPending.get().coerceAtLeast(1),
                            activeLabel = job.colorProfile.label,
                            lastStatus = "",
                        )
                    }
                    ProcessingForegroundService.startOrUpdate(appCtx, totalPending.get().coerceAtLeast(1))
                    processJob(job, processor)
                    val remaining = totalPending.decrementAndGet().coerceAtLeast(0)
                    _state.update {
                        it.copy(
                            pendingCount = remaining,
                            activeLabel = if (remaining == 0) "" else it.activeLabel,
                        )
                    }
                    if (remaining > 0) {
                        ProcessingForegroundService.startOrUpdate(appCtx, remaining)
                    }
                }
            } finally {
                isWorkerRunning.set(false)
                // Handle tiny race where a job was enqueued right as queue.poll() returned null.
                if (queue.isNotEmpty()) {
                    startWorkerIfNeeded(appCtx)
                } else {
                    ProcessingForegroundService.stop(appCtx)
                }
            }
        }
    }

    private fun processJob(job: SpooledBurstJob, processor: PhotoProcessor) {
        // Persist incremented attempt count BEFORE allocating native/direct buffers so even a hard
        // kernel OOM kill counts against MAX_JOB_ATTEMPTS and never loops on every launch!
        val trackedJob = job.copy(attempts = job.attempts + 1)
        if (job.dir.exists()) {
            persistJobMeta(trackedJob)
        }
        var handle = 0L
        try {
            if (job.frames.isEmpty()) {
                _state.update { it.copy(lastError = "Queued burst had no frames.") }
                return
            }

            // Allocate 1 reusable direct buffer (one frame size) for lucky-frame scoring + streaming merge.
            val maxBytes = job.frames.maxOf { it.byteSize }
            val bufA = ByteBuffer.allocateDirect(maxBytes)

            var meta = job.meta
            val mode = job.captureMode
            val colorProfile = job.colorProfile
            val width = job.cameraProfile.rawSize.width
            val height = job.cameraProfile.rawSize.height

            // Lucky-Frame Reference Selection: reuse inline sharpness scored during capture
            // (cuts flash reads ~50%!), falling back to reading from disk only for legacy spools.
            var refIdx = 0
            var bestSharp = -1f
            val scores = FloatArray(job.frames.size)
            for (i in job.frames.indices) {
                val fi = job.frames[i]
                val s = if (fi.sharpnessScore >= 0f) {
                    fi.sharpnessScore
                } else {
                    if (!readFileIntoBuffer(fi.file, bufA, fi.byteSize)) continue
                    bufA.rewind()
                    NativeIspBridge.computeSharpness(
                        rawDirect = bufA,
                        rowStrideBytes = fi.rowStride,
                        pixelStrideBytes = fi.pixelStride,
                        width = width,
                        height = height,
                        hasFace = meta.hasFace,
                        faceRect = meta.faceRect,
                    )
                }
                scores[i] = s
                if (s > bestSharp) {
                    bestSharp = s
                    refIdx = i
                }
            }
            Log.i(TAG, "Job ${job.id}: lucky ref=$refIdx/${job.frames.size} (sharp=%.1f, face=${meta.hasFace})".format(bestSharp))

            val fRef = job.frames[refIdx]
            // Match exact CaptureResult metadata to the chosen lucky reference frame when available!
            fRef.captureResult?.let { refResult ->
                val prevComment = meta.telemetryComment
                val prevNat = meta.naturalBlend
                val prevDehaze = meta.dehazeBlackShift
                val prevClamped = prevComment.contains("clamped=1")
                val rebuilt = CameraCharacteristicsHelper.buildFrameMeta(
                    profile = job.cameraProfile,
                    result = refResult,
                    deviceRotationDeg = meta.rotationDeg,
                    useGpuFinish = meta.useGpuFinish,
                    autoLighting = meta.autoLighting,
                    highlightGuard = meta.highlightGuard,
                    detailPreset = meta.detailPreset,
                    zoomRatio = meta.zoomRatio,
                )
                meta = rebuilt.copy(
                    rotationDeg = meta.rotationDeg,
                    naturalBlend = prevNat,
                    dehazeBlackShift = prevDehaze,
                    telemetryComment = com.takian.redmi17cam.camera.AutoSceneController.patchTelemetryActuals(
                        telemetry = prevComment,
                        actualIso = rebuilt.iso,
                        actualExpNs = rebuilt.exposureTimeNs,
                        clamped = prevClamped,
                        refIdx = refIdx,
                    ),
                )
            }
            if (!readFileIntoBuffer(fRef.file, bufA, fRef.byteSize)) {
                _state.update { it.copy(lastError = "Failed to read spooled reference frame.") }
                return
            }
            bufA.rewind()
            handle = NativeIspBridge.beginBurst(bufA, fRef.rowStride, fRef.pixelStride, meta, mode, colorProfile)
            if (handle == 0L) {
                _state.update { it.copy(lastError = "Native ISP failed to initialize burst.") }
                return
            }

            // Merge remaining frames, dropping severely blurry frames (< 45% of sharpest reference),
            // while keeping a floor of at least 2 frames in a multi-frame burst so dark scenes never
            // collapse unnecessarily to a single noisy frame.
            val minSharpAccept = bestSharp * 0.45f
            val secondBestIdx = job.frames.indices
                .filter { it != refIdx }
                .maxByOrNull { scores[it] } ?: -1
            val refExpIso = run {
                val rExp = fRef.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME)
                    ?: fRef.exposureTimeNs.takeIf { it > 0L }
                    ?: meta.exposureTimeNs
                val rIso = fRef.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY)
                    ?: fRef.iso.takeIf { it > 0 }
                    ?: meta.iso
                (rExp.toDouble() * rIso.toDouble()).coerceAtLeast(1.0)
            }
            for (i in job.frames.indices) {
                if (i == refIdx) continue
                if (bestSharp > 0f && scores[i] < minSharpAccept && i != secondBestIdx) {
                    Log.i(TAG, "Job ${job.id}: dropped blurry frame $i (%.1f < %.1f)".format(scores[i], minSharpAccept))
                    continue
                }
                val fi = job.frames[i]
                if (!readFileIntoBuffer(fi.file, bufA, fi.byteSize)) continue
                bufA.rewind()
                val frameExpNs = fi.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME)
                    ?: fi.exposureTimeNs
                val frameIso = fi.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY)
                    ?: fi.iso
                val expMulOverride = if (frameExpNs > 0L && frameIso > 0) {
                    (refExpIso / (frameExpNs.toDouble() * frameIso.toDouble())).toFloat().coerceIn(0.5f, 6.5f)
                } else {
                    0f
                }
                val ok = NativeIspBridge.addFrame(handle, bufA, fi.rowStride, fi.pixelStride, expMulOverride)
                if (!ok) Log.w(TAG, "Job ${job.id}: addFrame returned false on frame $i")
            }

            // Finish & save consumes and frees `handle` internally.
            val finishedHandle = handle
            handle = 0L
            val saved = kotlinx.coroutines.runBlocking {
                processor.finishAndSave(
                    handle = finishedHandle,
                    meta = meta,
                    cameraProfile = job.cameraProfile,
                    colorProfile = colorProfile,
                    captureMode = mode,
                    ultraHdrEnabled = job.ultraHdrEnabled,
                    saveDngEnabled = job.saveDngEnabled,
                    mirrorSelfie = job.mirrorSelfie,
                )
            }
            if (saved != null) {
                runCatching { job.dir.deleteRecursively() }
                val dngNote = if (saved.dngUri != null) " + DNG" else ""
                val gpuNote = if (saved.stats.usedVulkanGpu) " • GPU" else ""
                _state.update {
                    it.copy(
                        lastSavedUri = saved.jpegUri,
                        lastStats = saved.stats,
                        lastStatus = "Saved (${colorProfile.label}$dngNote$gpuNote)",
                        lastError = null,
                    )
                }
            } else {
                Log.w(TAG, "Job ${job.id} did not save; keeping spool on disk (attempt ${trackedJob.attempts}/$MAX_JOB_ATTEMPTS)")
                _state.update { it.copy(lastError = "Failed to save burst — will retry on next launch.") }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Background HDR+ job ${job.id} failed (attempt ${trackedJob.attempts}/$MAX_JOB_ATTEMPTS)", t)
            if (handle != 0L) {
                NativeIspBridge.abortBurst(handle)
                handle = 0L
            }
            _state.update { it.copy(lastError = "Background processing failed: ${t.message}") }
        } finally {
            if (trackedJob.attempts >= MAX_JOB_ATTEMPTS && job.dir.exists()) {
                Log.w(TAG, "Deleting exhausted spool ${job.id} after $MAX_JOB_ATTEMPTS failed attempts")
                runCatching { job.dir.deleteRecursively() }
            }
        }
    }

    private fun readFileIntoBuffer(file: File, buffer: ByteBuffer, expectedBytes: Int): Boolean {
        return try {
            buffer.clear()
            buffer.limit(expectedBytes)
            RandomAccessFile(file, "r").use { raf ->
                val ch = raf.channel
                while (buffer.hasRemaining()) {
                    val read = ch.read(buffer)
                    if (read <= 0) break
                }
            }
            buffer.flip()
            buffer.remaining() == expectedBytes
        } catch (e: Exception) {
            Log.w(TAG, "Failed reading spooled frame ${file.name}", e)
            false
        }
    }
}

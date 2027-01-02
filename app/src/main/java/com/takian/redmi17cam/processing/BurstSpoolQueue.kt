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
import java.io.RandomAccessFile
import java.nio.ByteBuffer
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
    private const val MIN_FREE_BYTES_FOR_SPOOL = 220L * 1024L * 1024L
    private const val MAX_QUEUED_JOBS = 2 // Strict bound for 4 GB RAM stability
    private const val ORPHAN_STALE_MS = 24L * 60L * 60L * 1000L // 24h retention for unprocessed spools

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

    fun hasEnoughSpace(context: Context): Boolean =
        spoolRoot(context).usableSpace > MIN_FREE_BYTES_FOR_SPOOL

    fun cleanupOrphans(context: Context) {
        val root = File(context.cacheDir, SPOOL_ROOT_NAME)
        if (!root.exists()) return
        val now = System.currentTimeMillis()
        root.listFiles()?.forEach { child ->
            if (!child.isDirectory) {
                runCatching { child.delete() }
                return@forEach
            }
            val refFrame = File(child, "frame_00.raw")
            val hasValidRef = refFrame.exists() && refFrame.length() > 0L
            val ageMs = now - child.lastModified()
            if (!hasValidRef || ageMs > ORPHAN_STALE_MS) {
                Log.i(TAG, "Cleaning stale/partial spool ${child.name} (hasRef=$hasValidRef, ageMin=${ageMs / 60_000L})")
                runCatching { child.deleteRecursively() }
            } else {
                Log.i(TAG, "Preserving recent unprocessed spool ${child.name} (ageMin=${ageMs / 60_000L})")
            }
        }
    }

    fun enqueue(context: Context, job: SpooledBurstJob) {
        val appCtx = context.applicationContext
        var evictedOldest = false
        while (totalPending.get() >= MAX_QUEUED_JOBS) {
            val oldest = queue.poll()
            if (oldest != null) {
                Log.w(TAG, "Queue full ($MAX_QUEUED_JOBS); evicting oldest queued burst ${oldest.id} to keep newest shot")
                runCatching { oldest.dir.deleteRecursively() }
                totalPending.decrementAndGet()
                evictedOldest = true
            } else {
                Log.w(TAG, "Queue full ($MAX_QUEUED_JOBS) with no waiting jobs to evict; dropping incoming burst to protect 4GB RAM")
                runCatching { job.dir.deleteRecursively() }
                _state.update { it.copy(lastError = "Processing busy—please wait a moment.") }
                return
            }
        }
        queue.add(job)
        val count = totalPending.incrementAndGet()
        _state.update {
            it.copy(
                pendingCount = count,
                activeLabel = if (it.activeLabel.isEmpty()) job.colorProfile.label else it.activeLabel,
                lastError = if (evictedOldest) "Queue full — replaced oldest waiting shot." else null,
            )
        }
        ProcessingForegroundService.startOrUpdate(appCtx, count)
        startWorkerIfNeeded(appCtx)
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

            // Lucky-Frame Reference Selection: score EVERY burst frame by face/center-weighted Laplacian variance.
            var refIdx = 0
            var bestSharp = -1f
            val scores = FloatArray(job.frames.size)
            for (i in job.frames.indices) {
                val fi = job.frames[i]
                if (!readFileIntoBuffer(fi.file, bufA, fi.byteSize)) continue
                bufA.rewind()
                val s = NativeIspBridge.computeSharpness(
                    rawDirect = bufA,
                    rowStrideBytes = fi.rowStride,
                    pixelStrideBytes = fi.pixelStride,
                    width = width,
                    height = height,
                    hasFace = meta.hasFace,
                    faceRect = meta.faceRect,
                )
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
            val refExpIso = (meta.exposureTimeNs.toDouble() * meta.iso.toDouble()).coerceAtLeast(1.0)
            for (i in job.frames.indices) {
                if (i == refIdx) continue
                if (bestSharp > 0f && scores[i] < minSharpAccept && i != secondBestIdx) {
                    Log.i(TAG, "Job ${job.id}: dropped blurry frame $i (%.1f < %.1f)".format(scores[i], minSharpAccept))
                    continue
                }
                val fi = job.frames[i]
                if (!readFileIntoBuffer(fi.file, bufA, fi.byteSize)) continue
                bufA.rewind()
                val frameExpNs = fi.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                val frameIso = fi.captureResult?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: 0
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
                _state.update { it.copy(lastError = "Failed to process burst.") }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Background HDR+ job ${job.id} failed", t)
            if (handle != 0L) {
                NativeIspBridge.abortBurst(handle)
                handle = 0L
            }
            _state.update { it.copy(lastError = "Background processing failed: ${t.message}") }
        } finally {
            runCatching { job.dir.deleteRecursively() }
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

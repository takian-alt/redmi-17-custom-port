package com.takian.redmi17cam.processing

import android.content.Context
import android.net.Uri
import android.util.Log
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
        root.listFiles()?.forEach { child ->
            runCatching { child.deleteRecursively() }
        }
    }

    fun enqueue(context: Context, job: SpooledBurstJob) {
        val appCtx = context.applicationContext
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

            // Allocate at most 2 reusable direct buffers (one frame size each) for sharpness + merge.
            val maxBytes = job.frames.maxOf { it.byteSize }
            val bufA = ByteBuffer.allocateDirect(maxBytes)
            val bufB = if (job.frames.size >= 2) ByteBuffer.allocateDirect(maxBytes) else null

            val f0 = job.frames[0]
            if (!readFileIntoBuffer(f0.file, bufA, f0.byteSize)) {
                _state.update { it.copy(lastError = "Failed to read spooled reference frame.") }
                return
            }

            val meta = job.meta
            val mode = job.captureMode
            val colorProfile = job.colorProfile
            val width = job.cameraProfile.rawSize.width
            val height = job.cameraProfile.rawSize.height

            if (job.frames.size == 1 || bufB == null) {
                bufA.rewind()
                handle = NativeIspBridge.beginBurst(bufA, f0.rowStride, f0.pixelStride, meta, mode, colorProfile)
                if (handle == 0L) {
                    _state.update { it.copy(lastError = "Native ISP failed to initialize burst.") }
                    return
                }
            } else {
                val f1 = job.frames[1]
                if (!readFileIntoBuffer(f1.file, bufB, f1.byteSize)) {
                    bufA.rewind()
                    handle = NativeIspBridge.beginBurst(bufA, f0.rowStride, f0.pixelStride, meta, mode, colorProfile)
                } else {
                    val sharp0 = NativeIspBridge.computeSharpness(bufA, f0.rowStride, f0.pixelStride, width, height)
                    val sharp1 = NativeIspBridge.computeSharpness(bufB, f1.rowStride, f1.pixelStride, width, height)
                    val useFrame1AsRef = sharp1 > sharp0 * 1.05f
                    Log.i(TAG, "Job ${job.id}: sharpest ref=${if (useFrame1AsRef) 1 else 0} (s0=%.1f, s1=%.1f)".format(sharp0, sharp1))

                    bufA.rewind()
                    bufB.rewind()
                    handle = if (useFrame1AsRef) {
                        NativeIspBridge.beginBurst(bufB, f1.rowStride, f1.pixelStride, meta, mode, colorProfile)
                    } else {
                        NativeIspBridge.beginBurst(bufA, f0.rowStride, f0.pixelStride, meta, mode, colorProfile)
                    }
                    if (handle == 0L) {
                        _state.update { it.copy(lastError = "Native ISP failed to initialize burst.") }
                        return
                    }

                    val ok = if (useFrame1AsRef) {
                        bufA.rewind()
                        NativeIspBridge.addFrame(handle, bufA, f0.rowStride, f0.pixelStride)
                    } else {
                        bufB.rewind()
                        NativeIspBridge.addFrame(handle, bufB, f1.rowStride, f1.pixelStride)
                    }
                    if (!ok) Log.w(TAG, "Job ${job.id}: addFrame returned false on second frame")
                }

                // Merge remaining frames (2..N) reusing bufA to keep RAM flat.
                for (i in 2 until job.frames.size) {
                    val fi = job.frames[i]
                    if (!readFileIntoBuffer(fi.file, bufA, fi.byteSize)) continue
                    val ok = NativeIspBridge.addFrame(handle, bufA, fi.rowStride, fi.pixelStride)
                    if (!ok) Log.w(TAG, "Job ${job.id}: addFrame returned false on frame $i")
                }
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

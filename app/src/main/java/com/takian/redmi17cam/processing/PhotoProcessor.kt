package com.takian.redmi17cam.processing

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Gainmap
import android.graphics.Matrix
import android.hardware.camera2.DngCreator
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import com.takian.redmi17cam.BuildConfig
import com.takian.redmi17cam.camera.CameraDeviceProfile
import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.FrameCaptureMeta
import com.takian.redmi17cam.camera.IspStats
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.abs
import kotlin.math.pow

data class SavedPhotoResult(
    val jpegUri: Uri,
    val dngUri: Uri?,
    val stats: IspStats,
)

/**
 * Single-active-job post-processing pipeline:
 *  1. Calls finalizeMerge() first so burst ref_/accum buffers are freed BEFORE allocating outRgb (36 MiB).
 *  2. Runs strip-based RCD + LSC + hot-pixel + Vulkan/CPU YUV finish ISP.
 *  3. Rotates (and mirrors selfie if needed) into a Bitmap.
 *  4. Attaches native Android 14+ Gainmap for Ultra HDR JPEG_R output when enabled.
 *  5. Saves JPEG (96% quality) + EXIF and optional pure merged 16-bit DNG to DCIM/Redmi17Cam.
 */
class PhotoProcessor(private val context: Context) {

    suspend fun finishAndSave(
        handle: Long,
        meta: FrameCaptureMeta,
        cameraProfile: CameraDeviceProfile,
        colorProfile: ColorProfile,
        captureMode: CaptureMode,
        ultraHdrEnabled: Boolean,
        saveDngEnabled: Boolean,
        mirrorSelfie: Boolean = true,
    ): SavedPhotoResult? = withContext(Dispatchers.Default) {
        val w = meta.width
        val h = meta.height
        val wantUltraHdr = ultraHdrEnabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE
        val gmW = if (wantUltraHdr) w / 4 else 0
        val gmH = if (wantUltraHdr) h / 4 else 0

        val outMergedBayer = if (saveDngEnabled && meta.captureResult != null) {
            ByteBuffer.allocateDirect(w * h * 2)
        } else {
            null
        }

        // Step 1: free burst align/merge buffers BEFORE allocating the 36 MiB RGB output buffer.
        val finalizedHandle = NativeIspBridge.finalizeMerge(handle, outMergedBayer)
        if (finalizedHandle == 0L) return@withContext null

        val outRgb: ByteBuffer
        val outGm: ByteBuffer?
        try {
            outRgb = ByteBuffer.allocateDirect(w * h * 3)
            outGm = if (wantUltraHdr) ByteBuffer.allocateDirect(gmW * gmH) else null
        } catch (e: OutOfMemoryError) {
            NativeIspBridge.abortFinish(finalizedHandle)
            Log.e(TAG, "OOM allocating output buffers", e)
            return@withContext null
        }

        val stats = NativeIspBridge.runFinish(
            finalizedHandle = finalizedHandle,
            profile = colorProfile,
            outRgbDirect = outRgb,
            outGainmapDirect = outGm,
            gainmapWidth = gmW,
            gainmapHeight = gmH,
        ) ?: return@withContext null

        Log.i(
            TAG,
            "ISP stats: ${stats.framesAccepted}/${stats.framesAccepted + stats.framesRejected} frames, " +
                "align=%.0fms merge=%.0fms finish=%.0fms gpu=${if (stats.usedVulkanGpu) "Vulkan" else "CPU"} " +
                "lsc=${stats.lscApplied} halNoise=${stats.noiseProfileFromHal} hotPx=${stats.hotPixelsFixed} " +
                "peakRSS=%.1fMiB".format(stats.alignMs, stats.mergeMs, stats.finishMs, stats.peakRssMb)
        )

        val rawBitmap = rgbBufferToBitmap(outRgb, w, h)
        val zoomedBitmap = cropZoomBitmap(rawBitmap, meta.zoomRatio)
        if (zoomedBitmap !== rawBitmap) rawBitmap.recycle()
        val shouldMirror = meta.isFront && mirrorSelfie
        // Memory optimization (4 GB RAM): for un-mirrored, un-zoomed SDR captures (standard rear HDR+/Night),
        // avoid allocating a second 48 MiB rotated Bitmap and write EXIF TAG_ORIENTATION directly instead!
        val useExifRotation = (!shouldMirror && !wantUltraHdr && meta.zoomRatio <= 1.02f)
        val rotatedBitmap = if (useExifRotation) {
            zoomedBitmap
        } else {
            rotateBitmap(zoomedBitmap, meta.rotationDeg, mirrorHorizontal = shouldMirror).also {
                if (it !== zoomedBitmap) zoomedBitmap.recycle()
            }
        }

        if (wantUltraHdr && outGm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val gmRaw = grayBufferToBitmap(outGm, gmW, gmH)
            val gmZoom = cropZoomBitmap(gmRaw, meta.zoomRatio)
            if (gmZoom !== gmRaw) gmRaw.recycle()
            val gmRot = rotateBitmap(gmZoom, meta.rotationDeg, mirrorHorizontal = shouldMirror)
            if (gmRot !== gmZoom) gmZoom.recycle()
            val gainmap = Gainmap(gmRot).apply {
                val minRatio = 2f.pow(stats.gainmapMinLog2.coerceIn(0f, 3f))
                val maxRatio = 2f.pow(stats.gainmapMaxLog2.coerceIn(0.5f, 4f)).coerceAtLeast(minRatio + 0.1f)
                setRatioMin(minRatio, minRatio, minRatio)
                setRatioMax(maxRatio, maxRatio, maxRatio)
                setGamma(1f, 1f, 1f)
                setEpsilonHdr(0f, 0f, 0f)
                setEpsilonSdr(0f, 0f, 0f)
                setDisplayRatioForFullHdr(maxRatio)
            }
            rotatedBitmap.gainmap = gainmap
        }

        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val baseName = "R17_${captureMode.name}_${colorProfile.name}_$timestamp"

        val exifOrient = if (useExifRotation) {
            when (((meta.rotationDeg % 360) + 360) % 360) {
                90 -> ExifInterface.ORIENTATION_ROTATE_90
                180 -> ExifInterface.ORIENTATION_ROTATE_180
                270 -> ExifInterface.ORIENTATION_ROTATE_270
                else -> ExifInterface.ORIENTATION_NORMAL
            }
        } else {
            ExifInterface.ORIENTATION_NORMAL
        }
        val telemetryWithMerge = com.takian.redmi17cam.camera.AutoSceneController.patchTelemetryMerge(
            telemetry = meta.telemetryComment,
            mergedFrames = stats.framesAccepted,
            totalFrames = stats.framesAccepted + stats.framesRejected,
            avgTileWeight = stats.avgTileWeight,
        )
        val metaWithMerge = if (telemetryWithMerge != meta.telemetryComment) {
            meta.copy(telemetryComment = telemetryWithMerge)
        } else {
            meta
        }
        val jpegUri = saveJpeg(rotatedBitmap, "$baseName.jpg", metaWithMerge, colorProfile, captureMode, exifOrient)
        rotatedBitmap.recycle()

        val dngUri = if (outMergedBayer != null && meta.captureResult != null) {
            outMergedBayer.rewind()
            saveDng(outMergedBayer, "$baseName.dng", cameraProfile, meta)
        } else {
            null
        }

        if (jpegUri == null) null else SavedPhotoResult(jpegUri, dngUri, stats)
    }

    suspend fun saveDiagnostics(reportText: String): Uri? = withContext(Dispatchers.IO) {
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val fileName = "Redmi17Cam_Diagnostics_$timestamp.txt"
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, fileName)
            put(MediaStore.Downloads.MIME_TYPE, "text/plain")
            put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/Redmi17Cam")
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return@withContext null
        try {
            resolver.openOutputStream(uri)?.use { out ->
                out.write(reportText.toByteArray(Charsets.UTF_8))
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            uri
        } catch (e: Exception) {
            Log.e(TAG, "Failed saving diagnostics report", e)
            resolver.delete(uri, null, null)
            null
        }
    }

    private fun rgbBufferToBitmap(rgbDirect: ByteBuffer, w: Int, h: Int): Bitmap {
        rgbDirect.rewind()
        val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        if (NativeIspBridge.fillArgbBitmap(rgbDirect, w, h, bitmap)) {
            return bitmap
        }
        rgbDirect.rewind()
        val rowBytes = ByteArray(w * 3)
        val rowPixels = IntArray(w)
        for (y in 0 until h) {
            rgbDirect.get(rowBytes)
            var src = 0
            for (x in 0 until w) {
                val r = rowBytes[src++].toInt() and 0xFF
                val g = rowBytes[src++].toInt() and 0xFF
                val b = rowBytes[src++].toInt() and 0xFF
                rowPixels[x] = Color.rgb(r, g, b)
            }
            bitmap.setPixels(rowPixels, 0, w, 0, y, w, 1)
        }
        return bitmap
    }

    private fun cropZoomBitmap(src: Bitmap, zoomRatio: Float): Bitmap {
        val z = zoomRatio.coerceIn(1.0f, 8.0f)
        if (z <= 1.02f) return src
        val cropW = (src.width / z).toInt().coerceIn(16, src.width)
        val cropH = (src.height / z).toInt().coerceIn(16, src.height)
        val x0 = (src.width - cropW) / 2
        val y0 = (src.height - cropH) / 2
        return Bitmap.createBitmap(src, x0, y0, cropW, cropH)
    }

    private fun grayBufferToBitmap(grayDirect: ByteBuffer, w: Int, h: Int): Bitmap {
        grayDirect.rewind()
        val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val rowBytes = ByteArray(w)
        val rowPixels = IntArray(w)
        for (y in 0 until h) {
            grayDirect.get(rowBytes)
            for (x in 0 until w) {
                val v = rowBytes[x].toInt() and 0xFF
                rowPixels[x] = Color.rgb(v, v, v)
            }
            bitmap.setPixels(rowPixels, 0, w, 0, y, w, 1)
        }
        return bitmap
    }

    private fun rotateBitmap(src: Bitmap, degrees: Int, mirrorHorizontal: Boolean): Bitmap {
        if (degrees == 0 && !mirrorHorizontal) return src
        val matrix = Matrix().apply {
            if (degrees != 0) postRotate(degrees.toFloat())
            if (mirrorHorizontal) postScale(-1f, 1f)
        }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    private fun saveJpeg(
        bitmap: Bitmap,
        displayName: String,
        meta: FrameCaptureMeta,
        profile: ColorProfile,
        mode: CaptureMode,
        exifOrientation: Int = ExifInterface.ORIENTATION_NORMAL,
    ): Uri? {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_DCIM}/Redmi17Cam")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        return try {
            // Stream JPEG directly into MediaStore OutputStream (saves ~8 MiB peak RAM vs ByteArrayOutputStream).
            val out = resolver.openOutputStream(uri) ?: error("No output stream")
            out.use {
                check(bitmap.compress(Bitmap.CompressFormat.JPEG, 96, it)) { "JPEG write failed" }
            }
            resolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                val exif = ExifInterface(pfd.fileDescriptor)
                val now = Date()
                val exifDate = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US).format(now)
                val subSec = SimpleDateFormat("SSS", Locale.US).format(now)
                val offsetMs = TimeZone.getDefault().getOffset(now.time)
                val sign = if (offsetMs >= 0) "+" else "-"
                val totalMin = abs(offsetMs) / 60_000
                val offsetStr = "%s%02d:%02d".format(Locale.US, sign, totalMin / 60, totalMin % 60)

                exif.setAttribute(ExifInterface.TAG_MAKE, "Redmi")
                exif.setAttribute(ExifInterface.TAG_MODEL, "Redmi 17")
                exif.setAttribute(
                    ExifInterface.TAG_SOFTWARE,
                    "Redmi17Cam v${BuildConfig.VERSION_NAME} ${mode.label} (${profile.label})"
                )
                exif.setAttribute(ExifInterface.TAG_DATETIME, exifDate)
                exif.setAttribute(ExifInterface.TAG_DATETIME_ORIGINAL, exifDate)
                exif.setAttribute(ExifInterface.TAG_SUBSEC_TIME_ORIGINAL, subSec)
                exif.setAttribute(ExifInterface.TAG_OFFSET_TIME_ORIGINAL, offsetStr)
                exif.setAttribute(ExifInterface.TAG_F_NUMBER, "%.2f".format(Locale.US, meta.apertureFNumber))
                exif.setAttribute(ExifInterface.TAG_FOCAL_LENGTH, "${(meta.focalLengthMm * 100).toInt()}/100")
                exif.setAttribute(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, meta.iso.toString())
                exif.setAttribute(
                    ExifInterface.TAG_EXPOSURE_TIME,
                    "%.6f".format(Locale.US, meta.exposureTimeNs / 1_000_000_000.0)
                )
                exif.setAttribute(ExifInterface.TAG_ORIENTATION, exifOrientation.toString())
                if (meta.telemetryComment.isNotEmpty()) {
                    // Plain ASCII key=val;key=val written in the same background pass (no orientation side effects).
                    exif.setAttribute(ExifInterface.TAG_USER_COMMENT, meta.telemetryComment)
                }
                exif.saveAttributes()
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            uri
        } catch (e: Exception) {
            Log.e(TAG, "Failed saving JPEG", e)
            resolver.delete(uri, null, null)
            null
        }
    }

    private fun saveDng(
        mergedBayerDirect: ByteBuffer,
        displayName: String,
        cameraProfile: CameraDeviceProfile,
        meta: FrameCaptureMeta,
    ): Uri? {
        val result = meta.captureResult ?: return null
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_DCIM}/Redmi17Cam")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        return try {
            DngCreator(cameraProfile.characteristics, result).use { creator ->
                // DNG stores un-mirrored linear RAW sensor data, so apply standard EXIF rotation tag.
                val normDeg = ((meta.rotationDeg % 360) + 360) % 360
                val exifOrient = when (normDeg) {
                    90 -> ExifInterface.ORIENTATION_ROTATE_90
                    180 -> ExifInterface.ORIENTATION_ROTATE_180
                    270 -> ExifInterface.ORIENTATION_ROTATE_270
                    else -> ExifInterface.ORIENTATION_NORMAL
                }
                creator.setOrientation(exifOrient)
                resolver.openOutputStream(uri)?.use { out ->
                    creator.writeByteBuffer(
                        out,
                        cameraProfile.rawSize,
                        mergedBayerDirect,
                        0L
                    )
                }
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            uri
        } catch (e: Exception) {
            Log.e(TAG, "Failed saving merged DNG", e)
            resolver.delete(uri, null, null)
            null
        }
    }

    companion object {
        private const val TAG = "Redmi17Cam"
    }
}

package com.takian.redmi17cam.processing

import android.graphics.Bitmap
import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.FrameCaptureMeta
import com.takian.redmi17cam.camera.IspStats
import java.nio.ByteBuffer

/**
 * Zero-copy JNI bridge into libredmi17isp.so.
 * v0.5.0: adds native fillArgbBitmap(), autoLighting, highlightGuard, and detailPreset controls.
 */
object NativeIspBridge {
    init {
        System.loadLibrary("redmi17isp")
    }

    fun computeSharpness(
        rawDirect: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        width: Int,
        height: Int,
        hasFace: Boolean = false,
        faceRect: FloatArray? = null,
    ): Float = nativeComputeSharpness(rawDirect, rowStrideBytes, pixelStrideBytes, width, height, hasFace, faceRect)

    fun fillArgbBitmap(
        rgbDirect: ByteBuffer,
        width: Int,
        height: Int,
        outBitmap: Bitmap,
    ): Boolean = nativeFillArgbBitmap(rgbDirect, width, height, outBitmap)

    fun beginBurst(
        refRawDirect: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        meta: FrameCaptureMeta,
        mode: CaptureMode,
        profile: ColorProfile,
    ): Long = nativeBeginBurst(
        refRawBuffer = refRawDirect,
        rowStrideBytes = rowStrideBytes,
        pixelStrideBytes = pixelStrideBytes,
        width = meta.width,
        height = meta.height,
        cfaPattern = meta.cfaPattern,
        blackLevelArr = meta.blackLevel,
        whiteLevel = meta.whiteLevel,
        wbGainsArr = meta.wbGains,
        ccmArr = meta.ccm,
        noiseProfileArr = meta.noiseProfile,
        noiseFromHal = meta.noiseFromHal,
        lscGainsArr = meta.lscGains,
        lscRows = meta.lscRows,
        lscCols = meta.lscCols,
        iso = meta.iso,
        exposureTimeNs = meta.exposureTimeNs,
        rotationDeg = meta.rotationDeg,
        isFront = meta.isFront,
        useGpuFinish = meta.useGpuFinish,
        autoLighting = meta.autoLighting,
        highlightGuard = meta.highlightGuard,
        detailPreset = meta.detailPreset,
        hasFace = meta.hasFace,
        faceRectArr = meta.faceRect,
        naturalBlend = meta.naturalBlend.coerceIn(0f, 1f),
        dehazeBlackShift = meta.dehazeBlackShift.coerceIn(0f, 0.025f),
        captureMode = mode.id,
        colorProfile = profile.id,
    )

    fun addFrame(
        handle: Long,
        rawDirect: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        exposureMulOverride: Float = 0f,
    ): Boolean = nativeAddFrame(handle, rawDirect, rowStrideBytes, pixelStrideBytes, exposureMulOverride)

    fun finalizeMerge(
        handle: Long,
        outMergedBayerDirect: ByteBuffer?,
    ): Long = nativeFinalizeMerge(handle, outMergedBayerDirect)

    fun runFinish(
        finalizedHandle: Long,
        profile: ColorProfile,
        outRgbDirect: ByteBuffer,
        outGainmapDirect: ByteBuffer?,
        gainmapWidth: Int,
        gainmapHeight: Int,
    ): IspStats? {
        val statsArr = DoubleArray(14)
        val ok = nativeRunFinish(
            finalizedHandle = finalizedHandle,
            colorProfile = profile.id,
            outRgbDirectBuffer = outRgbDirect,
            outGainmapDirectBufferOrNull = outGainmapDirect,
            gainmapWidth = gainmapWidth,
            gainmapHeight = gainmapHeight,
            outStatsArray = statsArr,
        )
        if (!ok) return null
        return IspStats(
            framesAccepted = statsArr[0].toInt(),
            framesRejected = statsArr[1].toInt(),
            avgTileWeight = statsArr[2].toFloat(),
            alignMs = statsArr[3],
            mergeMs = statsArr[4],
            finishMs = statsArr[5],
            peakRssMb = statsArr[6] / 1024.0,
            gainmapMinLog2 = statsArr[7].toFloat(),
            gainmapMaxLog2 = statsArr[8].toFloat(),
            hotPixelsFixed = statsArr[9].toInt(),
            lscApplied = statsArr[10] > 0.5,
            noiseProfileFromHal = statsArr[11] > 0.5,
            usedVulkanGpu = statsArr[12] > 0.5,
            subpixelActive = statsArr[13] > 0.5,
        )
    }

    fun abortBurst(handle: Long) {
        if (handle != 0L) nativeAbortBurst(handle)
    }

    fun abortFinish(finalizedHandle: Long) {
        if (finalizedHandle != 0L) nativeAbortFinish(finalizedHandle)
    }

    private external fun nativeComputeSharpness(
        rawBuffer: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        width: Int,
        height: Int,
        hasFace: Boolean,
        faceRectArr: FloatArray?,
    ): Float

    private external fun nativeFillArgbBitmap(
        rgbDirectBuffer: ByteBuffer,
        width: Int,
        height: Int,
        outBitmap: Bitmap,
    ): Boolean

    private external fun nativeBeginBurst(
        refRawBuffer: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        width: Int,
        height: Int,
        cfaPattern: Int,
        blackLevelArr: FloatArray,
        whiteLevel: Float,
        wbGainsArr: FloatArray,
        ccmArr: FloatArray,
        noiseProfileArr: FloatArray,
        noiseFromHal: Boolean,
        lscGainsArr: FloatArray?,
        lscRows: Int,
        lscCols: Int,
        iso: Int,
        exposureTimeNs: Long,
        rotationDeg: Int,
        isFront: Boolean,
        useGpuFinish: Boolean,
        autoLighting: Boolean,
        highlightGuard: Boolean,
        detailPreset: Int,
        hasFace: Boolean,
        faceRectArr: FloatArray,
        naturalBlend: Float,
        dehazeBlackShift: Float,
        captureMode: Int,
        colorProfile: Int,
    ): Long

    private external fun nativeAddFrame(
        handle: Long,
        rawBuffer: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        exposureMulOverride: Float,
    ): Boolean

    private external fun nativeFinalizeMerge(
        handle: Long,
        outMergedBayerDirectBufferOrNull: ByteBuffer?,
    ): Long

    private external fun nativeRunFinish(
        finalizedHandle: Long,
        colorProfile: Int,
        outRgbDirectBuffer: ByteBuffer,
        outGainmapDirectBufferOrNull: ByteBuffer?,
        gainmapWidth: Int,
        gainmapHeight: Int,
        outStatsArray: DoubleArray,
    ): Boolean

    private external fun nativeAbortBurst(handle: Long)
    private external fun nativeAbortFinish(finalizedHandle: Long)
}

package com.takian.redmi17cam.processing

import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.FrameCaptureMeta
import com.takian.redmi17cam.camera.IspStats
import java.nio.ByteBuffer

/**
 * Zero-copy JNI bridge into libredmi17isp.so.
 * Accepts direct ByteBuffers straight from Camera2 ImageReader planes so no 25 MiB
 * Java-heap copy ever happens during burst capture.
 */
object NativeIspBridge {
    init {
        System.loadLibrary("redmi17isp")
    }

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
        iso = meta.iso,
        exposureTimeNs = meta.exposureTimeNs,
        rotationDeg = meta.rotationDeg,
        isFront = meta.isFront,
        captureMode = mode.id,
        colorProfile = profile.id,
    )

    fun addFrame(
        handle: Long,
        rawDirect: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
    ): Boolean = nativeAddFrame(handle, rawDirect, rowStrideBytes, pixelStrideBytes)

    fun finishBurst(
        handle: Long,
        profile: ColorProfile,
        outRgbDirect: ByteBuffer,
        outGainmapDirect: ByteBuffer?,
        gainmapWidth: Int,
        gainmapHeight: Int,
        outMergedBayerDirect: ByteBuffer?,
    ): IspStats? {
        val statsArr = DoubleArray(9)
        val ok = nativeFinishBurst(
            handle = handle,
            colorProfile = profile.id,
            outRgbDirectBuffer = outRgbDirect,
            outGainmapDirectBufferOrNull = outGainmapDirect,
            gainmapWidth = gainmapWidth,
            gainmapHeight = gainmapHeight,
            outMergedBayerDirectBufferOrNull = outMergedBayerDirect,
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
        )
    }

    fun abortBurst(handle: Long) {
        if (handle != 0L) nativeAbortBurst(handle)
    }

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
        iso: Int,
        exposureTimeNs: Long,
        rotationDeg: Int,
        isFront: Boolean,
        captureMode: Int,
        colorProfile: Int,
    ): Long

    private external fun nativeAddFrame(
        handle: Long,
        rawBuffer: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
    ): Boolean

    private external fun nativeFinishBurst(
        handle: Long,
        colorProfile: Int,
        outRgbDirectBuffer: ByteBuffer,
        outGainmapDirectBufferOrNull: ByteBuffer?,
        gainmapWidth: Int,
        gainmapHeight: Int,
        outMergedBayerDirectBufferOrNull: ByteBuffer?,
        outStatsArray: DoubleArray,
    ): Boolean

    private external fun nativeAbortBurst(handle: Long)
}

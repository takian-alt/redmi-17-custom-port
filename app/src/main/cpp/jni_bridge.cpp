#include "finish_isp.h"
#include "isp_types.h"
#include "streaming_align_merge.h"

#include <android/log.h>
#include <jni.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#define LOG_TAG "Redmi17ISP"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct BurstSession {
    r17isp::StreamingAlignMerge merger;
    r17isp::FrameMetadata meta;
    r17isp::CaptureMode mode = r17isp::CaptureMode::HDR_PLUS;
    r17isp::ColorProfile profile = r17isp::ColorProfile::PIXEL;
};

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeBeginBurst(
    JNIEnv* env,
    jobject /*thiz*/,
    jobject refRawBuffer,
    jint rowStrideBytes,
    jint pixelStrideBytes,
    jint width,
    jint height,
    jint cfaPattern,
    jfloatArray blackLevelArr,
    jfloat whiteLevel,
    jfloatArray wbGainsArr,
    jfloatArray ccmArr,
    jint iso,
    jlong exposureTimeNs,
    jint rotationDeg,
    jboolean isFront,
    jint captureMode,
    jint colorProfile) {
    if (!refRawBuffer) return 0;
    auto* rawPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(refRawBuffer));
    if (!rawPtr) {
        LOGE("refRawBuffer is not a direct ByteBuffer");
        return 0;
    }

    auto session = std::make_unique<BurstSession>();
    session->meta.width = width;
    session->meta.height = height;
    session->meta.cfa = static_cast<r17isp::CfaPattern>(cfaPattern);
    session->meta.whiteLevel = whiteLevel;
    session->meta.iso = iso;
    session->meta.exposureTimeNs = exposureTimeNs;
    session->meta.rotationDeg = rotationDeg;
    session->meta.isFront = (isFront == JNI_TRUE);
    session->mode = static_cast<r17isp::CaptureMode>(captureMode);
    session->profile = static_cast<r17isp::ColorProfile>(colorProfile);

    if (blackLevelArr && env->GetArrayLength(blackLevelArr) >= 4) {
        env->GetFloatArrayRegion(blackLevelArr, 0, 4, session->meta.blackLevel);
    }
    if (wbGainsArr && env->GetArrayLength(wbGainsArr) >= 4) {
        env->GetFloatArrayRegion(wbGainsArr, 0, 4, session->meta.wbGains);
    }
    if (ccmArr && env->GetArrayLength(ccmArr) >= 9) {
        env->GetFloatArrayRegion(ccmArr, 0, 9, session->meta.ccm);
    }

    if (!session->merger.init(rawPtr, rowStrideBytes, pixelStrideBytes,
                              session->meta, session->mode, session->profile)) {
        LOGE("StreamingAlignMerge::init failed for %dx%d", width, height);
        return 0;
    }
    return reinterpret_cast<jlong>(session.release());
}

JNIEXPORT jboolean JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeAddFrame(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobject rawBuffer,
    jint rowStrideBytes,
    jint pixelStrideBytes) {
    if (handle == 0 || !rawBuffer) return JNI_FALSE;
    auto* session = reinterpret_cast<BurstSession*>(handle);
    auto* rawPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rawBuffer));
    if (!rawPtr) return JNI_FALSE;
    return session->merger.accumulate(rawPtr, rowStrideBytes, pixelStrideBytes) ? JNI_TRUE : JNI_FALSE;
}

/**
 * Finalizes burst merge + runs strip-based finishing ISP.
 * outStatsArray (optional, length >= 9):
 *   [0] framesAccepted, [1] framesRejected, [2] avgTileWeight,
 *   [3] alignMs, [4] mergeMs, [5] finishMs,
 *   [6] peakRssKb, [7] gainmapMinLog2, [8] gainmapMaxLog2
 */
JNIEXPORT jboolean JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeFinishBurst(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jint colorProfile,
    jobject outRgbDirectBuffer,
    jobject outGainmapDirectBufferOrNull,
    jint gainmapWidth,
    jint gainmapHeight,
    jobject outMergedBayerDirectBufferOrNull,
    jdoubleArray outStatsArray) {
    if (handle == 0 || !outRgbDirectBuffer) return JNI_FALSE;
    std::unique_ptr<BurstSession> session(reinterpret_cast<BurstSession*>(handle));

    auto* outRgb = static_cast<uint8_t*>(env->GetDirectBufferAddress(outRgbDirectBuffer));
    if (!outRgb) return JNI_FALSE;

    uint8_t* outGm = nullptr;
    if (outGainmapDirectBufferOrNull) {
        outGm = static_cast<uint8_t*>(env->GetDirectBufferAddress(outGainmapDirectBufferOrNull));
    }

    std::vector<uint16_t> merged = session->merger.finalize();
    if (merged.empty()) {
        LOGE("finalize() returned empty buffer");
        return JNI_FALSE;
    }

    // Optional merged 16-bit Bayer dump for DNG export.
    if (outMergedBayerDirectBufferOrNull) {
        auto* outBayer = static_cast<uint8_t*>(env->GetDirectBufferAddress(outMergedBayerDirectBufferOrNull));
        const jlong cap = env->GetDirectBufferCapacity(outMergedBayerDirectBufferOrNull);
        const size_t bytesNeeded = merged.size() * sizeof(uint16_t);
        if (outBayer && cap >= static_cast<jlong>(bytesNeeded)) {
            std::memcpy(outBayer, merged.data(), bytesNeeded);
        }
    }

    r17isp::BurstStats stats = session->merger.stats();
    const bool ok = r17isp::runFinishIsp(
        merged.data(),
        session->meta,
        static_cast<r17isp::ColorProfile>(colorProfile),
        session->mode,
        outRgb,
        outGm,
        gainmapWidth,
        gainmapHeight,
        stats);

    // Release merged Bayer memory immediately.
    std::vector<uint16_t>().swap(merged);

    LOGI("Burst done: accepted=%d rejected=%d avgW=%.2f align=%.1fms merge=%.1fms finish=%.1fms peakRss=%lldKB",
         stats.framesAccepted, stats.framesRejected, stats.avgTileWeight,
         stats.alignMs, stats.mergeMs, stats.finishMs,
         static_cast<long long>(stats.peakRssKb));

    if (outStatsArray && env->GetArrayLength(outStatsArray) >= 9) {
        const jdouble arr[9] = {
            static_cast<jdouble>(stats.framesAccepted),
            static_cast<jdouble>(stats.framesRejected),
            static_cast<jdouble>(stats.avgTileWeight),
            stats.alignMs,
            stats.mergeMs,
            stats.finishMs,
            static_cast<jdouble>(stats.peakRssKb),
            static_cast<jdouble>(stats.gainmapMinLog2),
            static_cast<jdouble>(stats.gainmapMaxLog2),
        };
        env->SetDoubleArrayRegion(outStatsArray, 0, 9, arr);
    }

    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeAbortBurst(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    if (handle != 0) {
        delete reinterpret_cast<BurstSession*>(handle);
    }
}

} // extern "C"

#include "finish_isp.h"
#include "isp_types.h"
#include "streaming_align_merge.h"

#include <android/bitmap.h>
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
    r17isp::ColorProfile profile = r17isp::ColorProfile::SIGNATURE;
};

struct FinalizedMerge {
    std::vector<uint16_t> mergedBayer;
    std::vector<float> hdrMap;
    int32_t hdrMapW = 0;
    int32_t hdrMapH = 0;
    r17isp::FrameMetadata meta;
    r17isp::CaptureMode mode = r17isp::CaptureMode::HDR_PLUS;
    r17isp::BurstStats stats;
};

} // namespace

extern "C" {

JNIEXPORT jfloat JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeComputeSharpness(
    JNIEnv* env,
    jobject /*thiz*/,
    jobject rawBuffer,
    jint rowStrideBytes,
    jint pixelStrideBytes,
    jint width,
    jint height,
    jboolean hasFace,
    jfloatArray faceRectArr) {
    if (!rawBuffer) return 0.f;
    auto* rawPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rawBuffer));
    if (!rawPtr) return 0.f;
    float fr[4] = {0.f, 0.f, 0.f, 0.f};
    const bool useFace = (hasFace == JNI_TRUE) && faceRectArr && env->GetArrayLength(faceRectArr) >= 4;
    if (useFace) {
        env->GetFloatArrayRegion(faceRectArr, 0, 4, fr);
    }
    return r17isp::computeRawSharpness(rawPtr, rowStrideBytes, pixelStrideBytes, width, height,
                                       useFace, fr[0], fr[1], fr[2], fr[3]);
}

JNIEXPORT jboolean JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeFillArgbBitmap(
    JNIEnv* env,
    jobject /*thiz*/,
    jobject rgbDirectBuffer,
    jint width,
    jint height,
    jobject outBitmap) {
    if (!rgbDirectBuffer || !outBitmap || width <= 0 || height <= 0) return JNI_FALSE;
    auto* srcRgb = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rgbDirectBuffer));
    const jlong cap = env->GetDirectBufferCapacity(rgbDirectBuffer);
    if (!srcRgb || cap < static_cast<jlong>(width) * height * 3) return JNI_FALSE;

    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, outBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) return JNI_FALSE;
    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        static_cast<int32_t>(info.width) != width ||
        static_cast<int32_t>(info.height) != height) {
        return JNI_FALSE;
    }

    void* dstVoid = nullptr;
    if (AndroidBitmap_lockPixels(env, outBitmap, &dstVoid) != ANDROID_BITMAP_RESULT_SUCCESS || !dstVoid) {
        return JNI_FALSE;
    }

    auto* dstBase = static_cast<uint8_t*>(dstVoid);
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* sp = srcRgb + static_cast<size_t>(y) * width * 3;
        uint32_t* dp = reinterpret_cast<uint32_t*>(dstBase + static_cast<size_t>(y) * info.stride);
        for (int32_t x = 0; x < width; ++x) {
            // Android RGBA_8888 in little-endian uint32: 0xAABBGGRR
            dp[x] = 0xFF000000u |
                    (static_cast<uint32_t>(sp[0])      ) |
                    (static_cast<uint32_t>(sp[1]) <<  8) |
                    (static_cast<uint32_t>(sp[2]) << 16);
            sp += 3;
        }
    }

    AndroidBitmap_unlockPixels(env, outBitmap);
    return JNI_TRUE;
}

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
    jfloatArray noiseProfileArr,
    jboolean noiseFromHal,
    jfloatArray lscGainsArr,
    jint lscRows,
    jint lscCols,
    jint iso,
    jlong exposureTimeNs,
    jint rotationDeg,
    jboolean isFront,
    jboolean useGpuFinish,
    jboolean autoLighting,
    jboolean highlightGuard,
    jint detailPreset,
    jboolean hasFace,
    jfloatArray faceRectArr,
    jfloat naturalBlend,
    jfloat dehazeBlackShift,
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
    session->meta.useGpuFinish = (useGpuFinish == JNI_TRUE);
    session->meta.autoLighting = (autoLighting == JNI_TRUE);
    session->meta.highlightGuard = (highlightGuard == JNI_TRUE);
    session->meta.detailPreset = detailPreset;
    session->meta.hasFace = (hasFace == JNI_TRUE);
    if (faceRectArr && env->GetArrayLength(faceRectArr) >= 4) {
        env->GetFloatArrayRegion(faceRectArr, 0, 4, session->meta.faceRect);
    }
    session->meta.naturalBlend = std::clamp(static_cast<float>(naturalBlend), 0.f, 1.f);
    session->meta.dehazeBlackShift = std::clamp(static_cast<float>(dehazeBlackShift), 0.f, 0.025f);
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
    if (noiseProfileArr && env->GetArrayLength(noiseProfileArr) >= 8) {
        float np[8]{};
        env->GetFloatArrayRegion(noiseProfileArr, 0, 8, np);
        for (int i = 0; i < 4; ++i) {
            session->meta.noise.s[i] = np[i * 2 + 0];
            session->meta.noise.o[i] = np[i * 2 + 1];
        }
        session->meta.noise.fromHal = (noiseFromHal == JNI_TRUE);
    }
    if (lscGainsArr && lscRows >= 2 && lscCols >= 2) {
        const jsize needed = lscRows * lscCols * 4;
        if (env->GetArrayLength(lscGainsArr) >= needed) {
            session->meta.lsc.rows = lscRows;
            session->meta.lsc.cols = lscCols;
            session->meta.lsc.gains.resize(static_cast<size_t>(needed));
            env->GetFloatArrayRegion(lscGainsArr, 0, needed, session->meta.lsc.gains.data());
        }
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
    jint pixelStrideBytes,
    jfloat exposureMulOverride) {
    if (handle == 0 || !rawBuffer) return JNI_FALSE;
    auto* session = reinterpret_cast<BurstSession*>(handle);
    auto* rawPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rawBuffer));
    if (!rawPtr) return JNI_FALSE;
    return session->merger.accumulate(rawPtr, rowStrideBytes, pixelStrideBytes,
                                      static_cast<float>(exposureMulOverride)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeFinalizeMerge(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobject outMergedBayerDirectBufferOrNull) {
    if (handle == 0) return 0;
    std::unique_ptr<BurstSession> session(reinterpret_cast<BurstSession*>(handle));

    auto fm = std::make_unique<FinalizedMerge>();
    fm->mergedBayer = session->merger.finalize();
    if (fm->mergedBayer.empty()) {
        LOGE("finalize() returned empty buffer");
        return 0;
    }
    fm->hdrMap = session->merger.hdrHighlightMap();
    fm->hdrMapW = session->merger.hdrMapWidth();
    fm->hdrMapH = session->merger.hdrMapHeight();
    fm->meta = std::move(session->meta);
    if (!fm->hdrMap.empty() && fm->hdrMapW > 0 && fm->hdrMapH > 0) {
        fm->meta.hdrMapW = fm->hdrMapW;
        fm->meta.hdrMapH = fm->hdrMapH;
        fm->meta.hdrHighlightMap = fm->hdrMap.data();
    }
    fm->mode = session->mode;
    fm->stats = session->merger.stats();
    session.reset();

    if (outMergedBayerDirectBufferOrNull) {
        auto* outBayer = static_cast<uint8_t*>(env->GetDirectBufferAddress(outMergedBayerDirectBufferOrNull));
        const jlong cap = env->GetDirectBufferCapacity(outMergedBayerDirectBufferOrNull);
        const size_t bytesNeeded = fm->mergedBayer.size() * sizeof(uint16_t);
        if (outBayer && cap >= static_cast<jlong>(bytesNeeded)) {
            std::memcpy(outBayer, fm->mergedBayer.data(), bytesNeeded);
        }
    }

    return reinterpret_cast<jlong>(fm.release());
}

/**
 * outStatsArray (length >= 14):
 *   [0] framesAccepted, [1] framesRejected, [2] avgTileWeight,
 *   [3] alignMs, [4] mergeMs, [5] finishMs,
 *   [6] peakRssKb, [7] gainmapMinLog2, [8] gainmapMaxLog2,
 *   [9] hotPixelsFixed, [10] lscApplied, [11] noiseProfileFromHal,
 *   [12] usedVulkanGpu, [13] subpixelActive
 */
JNIEXPORT jboolean JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeRunFinish(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong finalizedHandle,
    jint colorProfile,
    jobject outRgbDirectBuffer,
    jobject outGainmapDirectBufferOrNull,
    jint gainmapWidth,
    jint gainmapHeight,
    jdoubleArray outStatsArray) {
    if (finalizedHandle == 0 || !outRgbDirectBuffer) return JNI_FALSE;
    std::unique_ptr<FinalizedMerge> fm(reinterpret_cast<FinalizedMerge*>(finalizedHandle));

    auto* outRgb = static_cast<uint8_t*>(env->GetDirectBufferAddress(outRgbDirectBuffer));
    if (!outRgb) return JNI_FALSE;

    uint8_t* outGm = nullptr;
    if (outGainmapDirectBufferOrNull) {
        outGm = static_cast<uint8_t*>(env->GetDirectBufferAddress(outGainmapDirectBufferOrNull));
    }

    const bool ok = r17isp::runFinishIsp(
        fm->mergedBayer.data(),
        fm->meta,
        static_cast<r17isp::ColorProfile>(colorProfile),
        fm->mode,
        outRgb,
        outGm,
        gainmapWidth,
        gainmapHeight,
        fm->stats,
        nullptr);

    fm->meta.hdrHighlightMap = nullptr;
    std::vector<uint16_t>().swap(fm->mergedBayer);
    std::vector<float>().swap(fm->hdrMap);

    LOGI("Burst done: accepted=%d rejected=%d avgW=%.2f align=%.1fms merge=%.1fms finish=%.1fms "
         "hotPx=%d lsc=%d halNoise=%d vulkan=%d subpx=%d peakRss=%lldKB",
         fm->stats.framesAccepted, fm->stats.framesRejected, fm->stats.avgTileWeight,
         fm->stats.alignMs, fm->stats.mergeMs, fm->stats.finishMs,
         fm->stats.hotPixelsFixed, fm->stats.lscApplied ? 1 : 0,
         fm->stats.noiseProfileFromHal ? 1 : 0, fm->stats.usedVulkanGpu ? 1 : 0,
         fm->stats.subpixelActive ? 1 : 0, static_cast<long long>(fm->stats.peakRssKb));

    if (outStatsArray && env->GetArrayLength(outStatsArray) >= 14) {
        const jdouble arr[14] = {
            static_cast<jdouble>(fm->stats.framesAccepted),
            static_cast<jdouble>(fm->stats.framesRejected),
            static_cast<jdouble>(fm->stats.avgTileWeight),
            fm->stats.alignMs,
            fm->stats.mergeMs,
            fm->stats.finishMs,
            static_cast<jdouble>(fm->stats.peakRssKb),
            static_cast<jdouble>(fm->stats.gainmapMinLog2),
            static_cast<jdouble>(fm->stats.gainmapMaxLog2),
            static_cast<jdouble>(fm->stats.hotPixelsFixed),
            fm->stats.lscApplied ? 1.0 : 0.0,
            fm->stats.noiseProfileFromHal ? 1.0 : 0.0,
            fm->stats.usedVulkanGpu ? 1.0 : 0.0,
            fm->stats.subpixelActive ? 1.0 : 0.0,
        };
        env->SetDoubleArrayRegion(outStatsArray, 0, 14, arr);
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

JNIEXPORT void JNICALL
Java_com_takian_redmi17cam_processing_NativeIspBridge_nativeAbortFinish(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong finalizedHandle) {
    if (finalizedHandle != 0) {
        delete reinterpret_cast<FinalizedMerge*>(finalizedHandle);
    }
}

} // extern "C"

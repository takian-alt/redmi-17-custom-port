package com.takian.redmi17cam.camera

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Per-automation feature flags. Any automation can be disabled in 1 line without
 * reverting the rest of the release or modifying locked C++ ISP constants.
 */
object AutoSceneFlags {
    @JvmField var ENABLE_AUTO_RICH_NATURAL_BLEND: Boolean = true
    @JvmField var ENABLE_AUTO_HISTOGRAM_GUARD: Boolean = true
    @JvmField var ENABLE_GYRO_STABILITY: Boolean = true
    @JvmField var ENABLE_AUTO_DEHAZE_CAP: Boolean = true
    @JvmField var ENABLE_DEBUG_EXIF_TELEMETRY: Boolean = true
    // Phase B/C/D/E reversible feature flags:
    @JvmField var ENABLE_SUBJECT_MOTION_VETO: Boolean = true
    @JvmField var ENABLE_REAR_FACE_AF: Boolean = true
    @JvmField var ENABLE_TRUE_HDR_GAINMAP: Boolean = true
    @JvmField var ENABLE_SCENE_LUT_BLENDING: Boolean = false
    @JvmField var ENABLE_ROW_BANDING_FIX: Boolean = false
    @JvmField var ENABLE_DARK_FRAME_CAL: Boolean = false
    @JvmField var ENABLE_STAGGERED_HDR_2EV: Boolean = false
    @JvmField var ENABLE_MULTI_ZONE_AWB: Boolean = false
    @JvmField var ENABLE_PSF_DECONVOLUTION: Boolean = false
    @JvmField var ENABLE_PET_TRACKER: Boolean = false
    @JvmField var ENABLE_PARALLAX_BOKEH: Boolean = false
}

/**
 * Immutable, strictly clamped output of [AutoSceneController].
 * Passed into Camera2 capture planning and EXIF telemetry; never mutates C++ baseline configs.
 */
data class AutoScenePlan(
    /** Smooth 0.0 (Rich/scenic) -> 1.0 (Natural/portrait) blend factor. */
    val naturalBlend: Float = 0f,
    /** Additional clamped EV bias delta in [-0.5, 0.0] for pre-capture highlight protection. */
    val highlightEvBias: Float = 0f,
    /** True when rolling 300-500ms stability window (excluding last 50ms tap jolt) indicates steady hands. */
    val isSteady: Boolean = false,
    /** True when preview frame-to-frame MAD indicates moving subjects/pets even with faces == 0. */
    val isSubjectMoving: Boolean = false,
    /** Recommended burst frame count delta (0 = keep default, +2 when steady in low light). */
    val burstFrameDelta: Int = 0,
    /** Suggested 50 Hz-safe shutter snap (ms) for auto-Night when steady; 0 = keep default. */
    val autoNightShutterMs: Int = 0,
    /** Clamped front-camera dehaze black-point shift in [0.0, 0.025]. */
    val dehazeBlackShift: Float = 0f,
    /** Compact plain-ASCII telemetry string for ExifInterface.TAG_USER_COMMENT. */
    val telemetryAscii: String = "",
)

/**
 * Lightweight preview histogram snapshot extracted from downsampled Y/RGB preview frames.
 */
data class PreviewHistogramSample(
    val meanLuma: Float = Float.NaN,
    val p5Luma: Float = Float.NaN,
    val clippedPct: Float = Float.NaN,       // 0..100
    val upperHighlightLuma: Float = Float.NaN, // max/p98 luma in upper half of frame (0..1)
)

/**
 * Timestamped angular velocity (rad/s) or linear acceleration (m/s^2) sample for stability estimation.
 */
data class MotionSample(
    val timestampMs: Long,
    val magnitude: Float,
)

/**
 * Isolated read-only Decision & Clamping Layer in Kotlin.
 * Keeps all 5 automations safely outside the locked C++ ISP core (`RearSignatureConfig` / `FrontSignatureConfig`).
 */
class AutoSceneController {
    private var consecutiveFaceFrames: Int = 0
    private var smoothNaturalBlend: Float = 0f

    private val motionHistory = ArrayDeque<MotionSample>()
    private val previewMadHistory = ArrayDeque<MotionSample>()

    fun reset() {
        consecutiveFaceFrames = 0
        smoothNaturalBlend = 0f
        synchronized(motionHistory) {
            motionHistory.clear()
        }
        synchronized(previewMadHistory) {
            previewMadHistory.clear()
        }
    }

    /** Records preview frame-to-frame Mean Absolute Difference [0..1] for subject-motion veto (even when faces == 0). */
    fun recordPreviewMotion(timestampMs: Long, mad01: Float) {
        if (!mad01.isFinite()) return
        synchronized(previewMadHistory) {
            previewMadHistory.addLast(MotionSample(timestampMs, mad01.coerceIn(0f, 1f)))
            val cutoff = timestampMs - 650L
            while (previewMadHistory.isNotEmpty() && previewMadHistory.first().timestampMs < cutoff) {
                previewMadHistory.removeFirst()
            }
            while (previewMadHistory.size > 32) {
                previewMadHistory.removeFirst()
            }
        }
    }

    /**
     * Records a motion sensor sample (gyro rad/s magnitude or linear accel m/s^2 fallback).
     * Automatically prunes samples older than 600ms to keep memory tiny and bounded.
     */
    fun recordMotionSample(timestampMs: Long, magnitude: Float) {
        if (!magnitude.isFinite()) return
        synchronized(motionHistory) {
            motionHistory.addLast(MotionSample(timestampMs, abs(magnitude)))
            val cutoff = timestampMs - 650L
            while (motionHistory.isNotEmpty() && motionHistory.first().timestampMs < cutoff) {
                motionHistory.removeFirst()
            }
            while (motionHistory.size > 128) {
                motionHistory.removeFirst()
            }
        }
    }

    /**
     * Updates debounced face tracking (Automation #1: Auto Rich-vs-Natural Blending).
     * Ignores tiny background/TV faces (< 3% of frame area) and requires >= 2 consecutive
     * preview frames before blending smoothly toward Natural (0.0 -> 1.0).
     */
    fun updateFaceState(hasValidFace: Boolean, faceAreaFraction: Float) {
        val cleanArea = sanitize(faceAreaFraction, 0f, 1f, 0f)
        val qualifies = hasValidFace && cleanArea >= MIN_FACE_AREA_FRACTION
        if (qualifies) {
            consecutiveFaceFrames = min(consecutiveFaceFrames + 1, 10)
        } else {
            consecutiveFaceFrames = 0
        }
        val target = if (consecutiveFaceFrames >= MIN_CONSECUTIVE_FACE_FRAMES) {
            // Larger close-up faces blend more smoothly toward Natural; small distant faces blend mildly.
            ((cleanArea - MIN_FACE_AREA_FRACTION) / 0.17f).coerceIn(0.35f, 1.0f)
        } else {
            0f
        }
        // Smooth exponential slew prevents frame-to-frame jumping if face flickers.
        smoothNaturalBlend = (smoothNaturalBlend + (target - smoothNaturalBlend) * 0.35f).coerceIn(0f, 1f)
    }

    /**
     * Computes a strictly clamped [AutoScenePlan] for the upcoming capture.
     * Respects manual user overrides (`manualEvIndex != 0`, `isManualNight`).
     */
    fun buildPlan(
        isFront: Boolean,
        manualEvIndex: Int,
        isManualNight: Boolean,
        hasMotionSensor: Boolean,
        nowMs: Long,
        histogram: PreviewHistogramSample?,
        faceCount: Int,
        previewIso: Int,
        previewExpNs: Long,
    ): AutoScenePlan {
        val naturalBlend = if (AutoSceneFlags.ENABLE_AUTO_RICH_NATURAL_BLEND) {
            sanitize(smoothNaturalBlend, 0f, 1f, 0f)
        } else {
            0f
        }

        val highlightEvBias = if (AutoSceneFlags.ENABLE_AUTO_HISTOGRAM_GUARD &&
            manualEvIndex == 0 && !isManualNight && histogram != null
        ) {
            val clipPct = sanitize(histogram.clippedPct, 0f, 100f, 0f)
            val meanLuma = sanitize(histogram.meanLuma, 0f, 1f, 0f)
            val upperHi = sanitize(histogram.upperHighlightLuma, 0f, 1f, 0f)
            // Decouple from rigid meanLuma >= 0.22 gate when upper-zone sky/window highlights exceed 0.92
            // (fixes shaded-canopy bypass while still never darkening night scenes for a single streetlight).
            val hasUpperSky = (upperHi > 0.92f && clipPct > 1.5f)
            val inDayIndoor = (meanLuma >= 0.22f && meanLuma <= 0.85f && clipPct > 1.0f)
            if (inDayIndoor || hasUpperSky) {
                val t = ((clipPct - 1.0f) / 6.5f).coerceIn(0f, 1f)
                sanitize(-(0.28f + 0.22f * t), -0.50f, 0.0f, 0f)
            } else {
                0f
            }
        } else {
            0f
        }
        // Automation #3: Gyro/Linear-Accel stability over [nowMs-400ms, nowMs-50ms] (excludes shutter tap jolt!).
        val isSteady = if (AutoSceneFlags.ENABLE_GYRO_STABILITY && hasMotionSensor) {
            computeSteadyWindow(nowMs)
        } else {
            false
        }
        val isSubjectMoving = AutoSceneFlags.ENABLE_SUBJECT_MOTION_VETO &&
            computeSubjectMoving(nowMs) && (previewIso < 600)
        val clipPctSafe = if (histogram != null) sanitize(histogram.clippedPct, 0f, 100f, 0f) else 0f
        // Gate Auto-Night strictly on true low light so lit indoor rooms with bright walls/screens
        // (clipPct >= 5.0% or ISO < 1200) never get hijacked into 80ms slow shutter.
        val isLowLight = (previewIso >= 1200 && clipPctSafe < 5.0f)
        val burstFrameDelta = if (AutoSceneFlags.ENABLE_GYRO_STABILITY && isSteady && isLowLight && !isSubjectMoving && !isManualNight) 2 else 0
        // Snap auto-night shutter strictly to 10ms multiples (50 Hz safe); veto when subjects/pets move!
        val autoNightShutterMs = if (AutoSceneFlags.ENABLE_GYRO_STABILITY &&
            isSteady && isLowLight && !isSubjectMoving && manualEvIndex == 0 && !isManualNight
        ) {
            if (isFront) 60 else 80
        } else {
            0
        }
        // Automation #4: Adaptive front-lens dehaze, hard-capped at <= 0.025.
        // Only ramps up when BOTH p5 luma is elevated AND bright backlight highlights (> 0.85) exist in upper half.
        val dehazeBlackShift = if (AutoSceneFlags.ENABLE_AUTO_DEHAZE_CAP && isFront && histogram != null) {
            val p5 = sanitize(histogram.p5Luma, 0f, 1f, 0f)
            val upperHi = sanitize(histogram.upperHighlightLuma, 0f, 1f, 0f)
            if (p5 > 0.08f && upperHi > 0.85f) {
                val p5T = ((p5 - 0.08f) / 0.22f).coerceIn(0f, 1f)
                val hiT = ((upperHi - 0.85f) / 0.14f).coerceIn(0f, 1f)
                sanitize(MAX_DEHAZE_BLACK_SHIFT * p5T * hiT, 0f, MAX_DEHAZE_BLACK_SHIFT, 0f)
            } else {
                0f
            }
        } else {
            0f
        }

        val telemetry = if (AutoSceneFlags.ENABLE_DEBUG_EXIF_TELEMETRY) {
            buildTelemetryAscii(
                iso = previewIso,
                expMs = previewExpNs / 1_000_000.0,
                clamped = false,
                faces = max(0, faceCount),
                clipPct = sanitize(histogram?.clippedPct ?: Float.NaN, 0f, 100f, -1f),
                naturalBlend = naturalBlend,
                evBias = highlightEvBias,
                steady = isSteady,
                dehaze = dehazeBlackShift,
                refIdx = 0,
            )
        } else {
            ""
        }

        return AutoScenePlan(
            naturalBlend = naturalBlend,
            highlightEvBias = highlightEvBias,
            isSteady = isSteady,
            isSubjectMoving = isSubjectMoving,
            burstFrameDelta = burstFrameDelta,
            autoNightShutterMs = autoNightShutterMs,
            dehazeBlackShift = dehazeBlackShift,
            telemetryAscii = telemetry,
        )
    }

    private fun computeSubjectMoving(nowMs: Long): Boolean {
        val windowStart = nowMs - 450L
        var maxMad = 0f
        synchronized(previewMadHistory) {
            for (s in previewMadHistory) {
                if (s.timestampMs >= windowStart && s.magnitude > maxMad) {
                    maxMad = s.magnitude
                }
            }
        }
        return maxMad > 0.045f
    }

    /**
     * Evaluates motion stability over [nowMs - 400ms, nowMs - 50ms], explicitly ignoring
     * the final 50ms finger-tap jolt on the shutter button.
     */
    private fun computeSteadyWindow(nowMs: Long): Boolean {
        val windowStart = nowMs - 400L
        val windowEnd = nowMs - 50L
        var sum = 0.0
        var maxMag = 0f
        var count = 0
        synchronized(motionHistory) {
            for (s in motionHistory) {
                if (s.timestampMs in windowStart..windowEnd) {
                    sum += s.magnitude
                    if (s.magnitude > maxMag) maxMag = s.magnitude
                    ++count
                }
            }
        }
        if (count < 3) return false
        val meanMag = (sum / count).toFloat()
        return meanMag < 0.18f && maxMag < 0.45f
    }

    companion object {
        const val MIN_CONSECUTIVE_FACE_FRAMES = 2
        const val MIN_FACE_AREA_FRACTION = 0.03f
        const val MAX_DEHAZE_BLACK_SHIFT = 0.025f

        /** NaN/Infinity-safe float sanitizer + hard clamp. */
        fun sanitize(value: Float, minVal: Float, maxVal: Float, fallback: Float): Float {
            if (!value.isFinite()) return fallback.coerceIn(minVal, maxVal)
            return value.coerceIn(minVal, maxVal)
        }

        /**
         * Highlight-aware Night exposure boost multiplier.
         * Reserves 2.5x-3.5x strictly for truly pitch-dark scenes; smoothly scales down to
         * 1.2x-1.6x when lit streets/streetlamps are already present so roads never blow out white.
         */
        fun computeNightBoostMultiplier(
            histogram: PreviewHistogramSample?,
            prevIso: Int,
        ): Double {
            val baseBoost = if (prevIso >= 800) 3.5 else 2.5
            if (histogram == null) return baseBoost
            val clipPct = sanitize(histogram.clippedPct, 0f, 100f, 0f)
            val upperHi = sanitize(histogram.upperHighlightLuma, 0f, 1f, 0f)
            val meanLuma = sanitize(histogram.meanLuma, 0f, 1f, 0f)

            val clipT = ((clipPct - 0.5f) / 4.5f).coerceIn(0f, 1f)
            val hiT = ((upperHi - 0.72f) / 0.23f).coerceIn(0f, 1f)
            val meanT = ((meanLuma - 0.14f) / 0.22f).coerceIn(0f, 1f)
            val urbanT = max(clipT, max(hiT * 0.75f, meanT * 0.85f)).coerceIn(0f, 1f)
            return (baseBoost + (1.25 - baseBoost) * urbanT.toDouble()).coerceIn(1.2, 3.5)
        }

        /**
         * Overwrites preview-estimated iso/expMs/clamped/refIdx fields in an existing ASCII telemetry
         * string with actual CaptureResult values from the burst / lucky reference frame.
         */
        fun patchTelemetryActuals(
            telemetry: String,
            actualIso: Int,
            actualExpNs: Long,
            clamped: Boolean,
            refIdx: Int,
        ): String {
            if (telemetry.isEmpty()) return ""
            val safeIso = max(0, actualIso)
            val safeExpMs = max(0.0, actualExpNs / 1_000_000.0)
            return telemetry
                .replace(Regex("iso=\\d+"), "iso=$safeIso")
                .replace(Regex("expMs=[0-9.]+"), java.lang.String.format(java.util.Locale.US, "expMs=%.1f", safeExpMs))
                .replace(Regex("clamped=\\d+"), "clamped=${if (clamped) 1 else 0}")
                .replace(Regex("refIdx=\\d+"), "refIdx=${max(0, refIdx)}")
        }

        /**
         * Appends or updates actual multi-frame merge stats (`merged=X/Y;avgW=Z.ZZ`) inside EXIF
         * TAG_USER_COMMENT so single-frame parallax/ghost fallbacks are never invisible in field logs.
         */
        fun patchTelemetryMerge(
            telemetry: String,
            mergedFrames: Int,
            totalFrames: Int,
            avgTileWeight: Float,
        ): String {
            val safeMerged = max(0, mergedFrames)
            val safeTotal = max(safeMerged, totalFrames)
            val safeAvgW = sanitize(avgTileWeight, 0f, 1f, 0f)
            val mergePart = java.lang.String.format(
                java.util.Locale.US,
                "merged=%d/%d;avgW=%.2f",
                safeMerged,
                safeTotal,
                safeAvgW,
            )
            if (telemetry.isEmpty()) return mergePart
            val stripped = telemetry
                .replace(Regex(";?merged=\\d+/\\d+"), "")
                .replace(Regex(";?avgW=[0-9.]+"), "")
                .trimEnd(';')
            return if (stripped.isEmpty()) mergePart else "$stripped;$mergePart"
        }

        /** Plain ASCII key=val;key=val string (avoids UTF-16 EXIF UNICODE prefix bugs). */
        fun buildTelemetryAscii(
            iso: Int,
            expMs: Double,
            clamped: Boolean,
            faces: Int,
            clipPct: Float,
            naturalBlend: Float,
            evBias: Float,
            steady: Boolean,
            dehaze: Float,
            refIdx: Int,
        ): String {
            val safeExp = if (expMs.isFinite()) expMs else 0.0
            val safeClip = if (clipPct.isFinite() && clipPct >= 0f) clipPct else -1f
            val safeNat = sanitize(naturalBlend, 0f, 1f, 0f)
            val safeEv = sanitize(evBias, -0.5f, 0.0f, 0f)
            val safeDehaze = sanitize(dehaze, 0f, MAX_DEHAZE_BLACK_SHIFT, 0f)
            return java.lang.String.format(
                java.util.Locale.US,
                "iso=%d;expMs=%.1f;clamped=%d;faces=%d;clipPct=%.1f;nat=%.2f;evBias=%.2f;steady=%d;dehaze=%.3f;refIdx=%d",
                max(0, iso),
                max(0.0, safeExp),
                if (clamped) 1 else 0,
                max(0, faces),
                safeClip,
                safeNat,
                safeEv,
                if (steady) 1 else 0,
                safeDehaze,
                max(0, refIdx),
            )
        }
    }
}

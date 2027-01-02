package com.takian.redmi17cam.ui

import android.content.Intent
import android.graphics.SurfaceTexture
import android.net.Uri
import android.os.Build
import android.view.TextureView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.FlashAuto
import androidx.compose.material.icons.rounded.FlashOff
import androidx.compose.material.icons.rounded.FlashOn
import androidx.compose.material.icons.rounded.HdrOn
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.takian.redmi17cam.camera.CameraUiState
import com.takian.redmi17cam.camera.CaptureMode
import com.takian.redmi17cam.camera.ColorProfile
import com.takian.redmi17cam.camera.DetailPreset
import com.takian.redmi17cam.camera.FlashMode
import com.takian.redmi17cam.camera.FocusModeOption
import kotlinx.coroutines.delay
import java.util.Locale

private val AccentSignature = Color(0xFF7DD3C0)
private val AccentAmber = Color(0xFFFFD166)
private val AccentPixel = Color(0xFF8AB4F8)
private val GlassBg = Color(0x88141414)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CameraScreen(
    state: CameraUiState,
    onRequestPermission: () -> Unit,
    onSurfaceReady: (SurfaceTexture) -> Unit,
    onSurfaceDestroyed: () -> Unit,
    onShutter: () -> Unit,
    onToggleCamera: () -> Unit,
    onSelectMode: (CaptureMode) -> Unit,
    onToggleProfile: () -> Unit,
    onCycleFlash: () -> Unit,
    onCycleFocus: () -> Unit,
    onZoomChange: (Float) -> Unit,
    onToggleAutoLighting: () -> Unit,
    onToggleHighlightGuard: () -> Unit,
    onSelectDetailPreset: (DetailPreset) -> Unit,
    onToggleUltraHdr: () -> Unit,
    onToggleSaveDng: () -> Unit,
    onToggleMirrorSelfie: () -> Unit = {},
    onToggleScreenFlash: () -> Unit = {},
    onCycleSelfTimer: () -> Unit = {},
    onToggleGridOverlay: () -> Unit = {},
    onToggleGpuFinish: () -> Unit,
    onToggleDebugStats: () -> Unit,
    onExportDiagnostics: () -> Unit,
    onFrameCountOverride: (Int) -> Unit,
    onSetSettingsVisible: (Boolean) -> Unit,
    onEvChange: (Int) -> Unit,
    onTapFocus: (Float, Float) -> Unit,
    onDismissError: () -> Unit,
    onCenterLumaSample: (Float) -> Unit = {},
    onHistogramSample: (com.takian.redmi17cam.camera.PreviewHistogramSample) -> Unit = {},
    onMotionMadSample: (Float) -> Unit = {},
    horizonTiltDeg: Float = 0f,
) {
    val context = LocalContext.current
    var focusTapPos by remember { mutableStateOf<Offset?>(null) }
    var lastLumaSampleMs by remember { mutableStateOf(0L) }
    val prevThumbLumas = remember { FloatArray(24 * 24) }
    var hasPrevThumb by remember { mutableStateOf(false) }
    var timerCountdown by remember { mutableStateOf(0) }

    LaunchedEffect(timerCountdown) {
        if (timerCountdown > 0) {
            delay(1000)
            if (timerCountdown == 1) {
                timerCountdown = 0
                onShutter()
            } else {
                timerCountdown -= 1
            }
        }
    }

    val triggerShutter = {
        if (state.selfTimerSeconds > 0 && timerCountdown == 0) {
            timerCountdown = state.selfTimerSeconds
        } else if (timerCountdown > 0) {
            timerCountdown = 0
        } else {
            onShutter()
        }
    }

    // Boost screen brightness briefly when front warm display fill-light is active during capture.
    val showScreenFlash = state.isFrontCamera && state.screenFlashEnabled && state.isCapturing
    val activity = context as? android.app.Activity
    LaunchedEffect(showScreenFlash) {
        val win = activity?.window ?: return@LaunchedEffect
        val lp = win.attributes
        lp.screenBrightness = if (showScreenFlash) 1.0f else android.view.WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        win.attributes = lp
    }

    LaunchedEffect(focusTapPos) {
        if (focusTapPos != null) {
            delay(1200)
            focusTapPos = null
        }
    }

    if (!state.hasCameraPermission) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.padding(32.dp)
            ) {
                Text("Redmi17Cam", color = Color.White, fontSize = 26.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(12.dp))
                Text(
                    "Camera access is required to capture multi-frame RAW HDR+ photos.",
                    color = Color(0xFFB0B0B0),
                    fontSize = 14.sp
                )
                Spacer(Modifier.height(24.dp))
                Button(onClick = onRequestPermission) {
                    Text("Grant Camera Permission")
                }
            }
        }
        return
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .statusBarsPadding()
            .navigationBarsPadding()
    ) {
        Column(modifier = Modifier.fillMaxSize()) {
            // Top bar: Flash | Look (Pixel/iPhone) | Ultra HDR | Settings
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                IconButton(onClick = onCycleFlash, enabled = state.hasFlash) {
                    Icon(
                        imageVector = when (state.flashMode) {
                            FlashMode.OFF -> Icons.Rounded.FlashOff
                            FlashMode.AUTO -> Icons.Rounded.FlashAuto
                            FlashMode.ON -> Icons.Rounded.FlashOn
                        },
                        contentDescription = "Flash",
                        tint = if (!state.hasFlash) Color.DarkGray else if (state.flashMode == FlashMode.OFF) Color.White else AccentAmber
                    )
                }

                // Switchable Color Profile pill: Signature (default) -> Pixel -> iPhone
                val profileAccent = when (state.colorProfile) {
                    ColorProfile.SIGNATURE -> AccentSignature
                    ColorProfile.PIXEL -> AccentPixel
                    ColorProfile.IPHONE -> AccentAmber
                }
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(50))
                        .background(GlassBg)
                        .border(1.dp, profileAccent, RoundedCornerShape(50))
                        .clickable { onToggleProfile() }
                        .padding(horizontal = 14.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Rounded.AutoAwesome,
                        contentDescription = null,
                        tint = profileAccent,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = state.colorProfile.label,
                        color = Color.White,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    val hdrSupported = Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE
                    IconButton(onClick = onToggleUltraHdr, enabled = hdrSupported) {
                        Icon(
                            imageVector = Icons.Rounded.HdrOn,
                            contentDescription = "Ultra HDR",
                            tint = if (state.ultraHdrEnabled && hdrSupported) AccentAmber else Color(0xFF888888)
                        )
                    }
                    IconButton(onClick = { onSetSettingsVisible(true) }) {
                        Icon(
                            imageVector = Icons.Rounded.Settings,
                            contentDescription = "Settings",
                            tint = Color.White
                        )
                    }
                }
            }

            // Viewfinder container
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                contentAlignment = Alignment.Center
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(state.previewAspectRatio)
                        .clip(RoundedCornerShape(16.dp))
                        .pointerInput(Unit) {
                            detectTapGestures { offset ->
                                focusTapPos = offset
                                onTapFocus(
                                    (offset.x / size.width).coerceIn(0f, 1f),
                                    (offset.y / size.height).coerceIn(0f, 1f)
                                )
                            }
                        }
                ) {
                    AndroidView(
                        modifier = Modifier.fillMaxSize(),
                        factory = { ctx ->
                            TextureView(ctx).apply {
                                surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                                    override fun onSurfaceTextureAvailable(
                                        surface: SurfaceTexture,
                                        width: Int,
                                        height: Int,
                                    ) {
                                        onSurfaceReady(surface)
                                    }

                                    override fun onSurfaceTextureSizeChanged(
                                        surface: SurfaceTexture,
                                        width: Int,
                                        height: Int,
                                    ) = Unit

                                    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                                        onSurfaceDestroyed()
                                        return true
                                    }

                                    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {
                                        val now = android.os.SystemClock.uptimeMillis()
                                        // Throttled to ~300ms off the hot draw path; outputs gamma-encoded sRGB [0..1].
                                        if (now - lastLumaSampleMs >= 300L) {
                                            lastLumaSampleMs = now
                                            runCatching {
                                                val bmp = getBitmap(24, 24) ?: return@runCatching
                                                val lumas = FloatArray(24 * 24)
                                                val upperLumas = FloatArray(12 * 24)
                                                var sumAll = 0.0
                                                var sumCenter = 0.0
                                                var cntCenter = 0
                                                var clippedCount = 0
                                                var idx = 0
                                                var uIdx = 0
                                                var madSum = 0.0
                                                for (y in 0 until 24) {
                                                    for (x in 0 until 24) {
                                                        val p = bmp.getPixel(x, y)
                                                        val rI = (p shr 16) and 0xFF
                                                        val gI = (p shr 8) and 0xFF
                                                        val bI = p and 0xFF
                                                        if (rI >= 250 || gI >= 250 || bI >= 250) {
                                                            ++clippedCount
                                                        }
                                                        val lum = (0.2126 * rI + 0.7152 * gI + 0.0722 * bI).toFloat() / 255f
                                                        if (hasPrevThumb) {
                                                            madSum += kotlin.math.abs(lum - prevThumbLumas[idx])
                                                        }
                                                        prevThumbLumas[idx] = lum
                                                        lumas[idx++] = lum
                                                        sumAll += lum
                                                        if (y < 12) {
                                                            upperLumas[uIdx++] = lum
                                                        }
                                                        if (y in 6 until 18 && x in 6 until 18) {
                                                            sumCenter += lum
                                                            ++cntCenter
                                                        }
                                                    }
                                                }
                                                if (hasPrevThumb) {
                                                    onMotionMadSample((madSum / lumas.size).toFloat())
                                                } else {
                                                    hasPrevThumb = true
                                                }
                                                bmp.recycle()
                                                lumas.sort()
                                                upperLumas.sort()
                                                val meanLuma = (sumAll / lumas.size).toFloat()
                                                val p5Luma = lumas[(lumas.size * 0.05f).toInt().coerceIn(0, lumas.lastIndex)]
                                                val upperHi = upperLumas[(upperLumas.size * 0.98f).toInt().coerceIn(0, upperLumas.lastIndex)]
                                                val clippedPct = (clippedCount.toFloat() / lumas.size.toFloat()) * 100f
                                                if (cntCenter > 0) {
                                                    onCenterLumaSample((sumCenter / cntCenter).toFloat())
                                                }
                                                onHistogramSample(
                                                    com.takian.redmi17cam.camera.PreviewHistogramSample(
                                                        meanLuma = meanLuma,
                                                        p5Luma = p5Luma,
                                                        clippedPct = clippedPct,
                                                        upperHighlightLuma = upperHi,
                                                    )
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    )

                    // Optional 3x3 rule-of-thirds composition grid + subtle horizon level bar.
                    if (state.showGridOverlay) {
                        Canvas(modifier = Modifier.fillMaxSize()) {
                            val lineColor = Color(0x55FFFFFF)
                            val w = size.width
                            val h = size.height
                            drawLine(lineColor, Offset(w / 3f, 0f), Offset(w / 3f, h), strokeWidth = 1.dp.toPx())
                            drawLine(lineColor, Offset(2f * w / 3f, 0f), Offset(2f * w / 3f, h), strokeWidth = 1.dp.toPx())
                            drawLine(lineColor, Offset(0f, h / 3f), Offset(w, h / 3f), strokeWidth = 1.dp.toPx())
                            drawLine(lineColor, Offset(0f, 2f * h / 3f), Offset(w, 2f * h / 3f), strokeWidth = 1.dp.toPx())

                            val absTilt = kotlin.math.abs(horizonTiltDeg)
                            if (absTilt <= 18f) {
                                val isLevel = absTilt <= 1.5f
                                val lvlColor = if (isLevel) AccentSignature else Color(0xAAFFFFFF)
                                val cx = w * 0.5f
                                val cy = h * 0.5f
                                val halfLen = 42.dp.toPx()
                                val rad = Math.toRadians(horizonTiltDeg.toDouble())
                                val dx = (kotlin.math.cos(rad) * halfLen).toFloat()
                                val dy = (kotlin.math.sin(rad) * halfLen).toFloat()
                                drawLine(
                                    color = lvlColor,
                                    start = Offset(cx - dx, cy - dy),
                                    end = Offset(cx + dx, cy + dy),
                                    strokeWidth = if (isLevel) 2.5.dp.toPx() else 1.5.dp.toPx(),
                                )
                            }
                        }
                    }

                    // Self-timer countdown overlay
                    if (timerCountdown > 0) {
                        Text(
                            text = "$timerCountdown",
                            color = Color.White,
                            fontSize = 72.sp,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.align(Alignment.Center)
                        )
                    }

                    // Tap-to-focus reticle
                    focusTapPos?.let { pos ->
                        Canvas(modifier = Modifier.fillMaxSize()) {
                            drawCircle(
                                color = AccentAmber,
                                radius = 34.dp.toPx(),
                                center = pos,
                                style = Stroke(width = 2.dp.toPx())
                            )
                        }
                    }

                    // Active lens & CFA chip
                    Surface(
                        color = GlassBg,
                        shape = RoundedCornerShape(50),
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(10.dp)
                    ) {
                        Text(
                            text = state.cameraLabel,
                            color = Color(0xFFE0E0E0),
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                        )
                    }

                    // Focus pill: AF -> MACRO -> AF-L (Back camera only)
                    if (state.hasMacroFocus || !state.isFrontCamera) {
                        val isActiveFocus = state.focusMode != FocusModeOption.AUTO
                        Surface(
                            color = if (isActiveFocus) AccentAmber else GlassBg,
                            shape = RoundedCornerShape(50),
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(10.dp)
                                .clickable { onCycleFocus() }
                        ) {
                            Text(
                                text = state.focusMode.label.uppercase(Locale.US),
                                color = if (isActiveFocus) Color.Black else Color.White,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                            )
                        }
                    }

                    // Zoom selector pills: 1x | 2x | 3x
                    Row(
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 10.dp)
                            .clip(RoundedCornerShape(50))
                            .background(GlassBg)
                            .padding(horizontal = 4.dp, vertical = 2.dp),
                        horizontalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        listOf(1.0f to "1×", 2.0f to "2×", 3.0f to "3×")
                            .filter { it.first <= state.maxDigitalZoom + 0.05f }
                            .forEach { (zVal, label) ->
                                val selected = kotlin.math.abs(state.zoomRatio - zVal) < 0.25f
                                Surface(
                                    color = if (selected) AccentAmber else Color.Transparent,
                                    shape = RoundedCornerShape(50),
                                    modifier = Modifier.clickable { onZoomChange(zVal) }
                                ) {
                                    Text(
                                        text = label,
                                        color = if (selected) Color.Black else Color.White,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                    )
                                }
                            }
                    }

                    // Subtle non-blocking Night-mode hint pill when HDR+ preview ISO > 2400 (Finding N2).
                    androidx.compose.animation.AnimatedVisibility(
                        visible = state.captureMode == CaptureMode.HDR_PLUS &&
                            state.previewIso > 2400 &&
                            !state.isCapturing &&
                            state.statusMessage.isEmpty(),
                        enter = fadeIn(),
                        exit = fadeOut(),
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 48.dp)
                    ) {
                        Surface(
                            color = GlassBg,
                            shape = RoundedCornerShape(50),
                            modifier = Modifier
                                .border(1.dp, AccentAmber.copy(alpha = 0.7f), RoundedCornerShape(50))
                                .clickable { onSelectMode(CaptureMode.NIGHT) }
                        ) {
                            Text(
                                text = "Low light · Try Night",
                                color = AccentAmber,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Medium,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                            )
                        }
                    }

                    // Status chip during burst / processing / saved (sits above zoom pills!)
                    androidx.compose.animation.AnimatedVisibility(
                        visible = state.statusMessage.isNotEmpty(),
                        enter = fadeIn(),
                        exit = fadeOut(),
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 48.dp)
                    ) {
                        Surface(color = GlassBg, shape = RoundedCornerShape(50)) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                            ) {
                                if (state.isCapturing || state.isProcessing) {
                                    CircularProgressIndicator(
                                        modifier = Modifier.size(14.dp),
                                        strokeWidth = 2.dp,
                                        color = AccentAmber
                                    )
                                    Spacer(Modifier.width(8.dp))
                                }
                                Text(
                                    text = state.statusMessage,
                                    color = Color.White,
                                    fontSize = 12.sp
                                )
                            }
                        }
                    }

                    // Optional debug stats overlay (TopStart below camera label -> NEVER overlaps Saved toast!)
                    if (state.showDebugStats && state.lastStats != null) {
                        val s = state.lastStats
                        Surface(
                            color = Color(0xBB000000),
                            shape = RoundedCornerShape(10.dp),
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .padding(start = 10.dp, top = 42.dp)
                        ) {
                            Text(
                                text = String.format(
                                    Locale.US,
                                    "Frames: %d/%d  w=%.2f  GPU=%s  MFSR=%s\nAlign: %.0fms  Merge: %.0fms  Finish: %.0fms\nLSC=%s  Noise=%s  HotPx=%d  RSS=%.1fMiB",
                                    s.framesAccepted,
                                    s.framesAccepted + s.framesRejected,
                                    s.avgTileWeight,
                                    if (s.usedVulkanGpu) "Vulkan" else "CPU",
                                    if (s.subpixelActive) "On" else "Off",
                                    s.alignMs,
                                    s.mergeMs,
                                    s.finishMs,
                                    if (s.lscApplied) "On" else "Off",
                                    if (s.noiseProfileFromHal) "HAL" else "Emp",
                                    s.hotPixelsFixed,
                                    s.peakRssMb
                                ),
                                color = Color(0xFF9BE7FF),
                                fontSize = 10.sp,
                                modifier = Modifier.padding(8.dp)
                            )
                        }
                    }
                }
            }

            // EV compensation slider
            val evFloat = state.evIndex * state.evStepFloat
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = String.format(Locale.US, "EV %+.1f", evFloat),
                    color = if (state.evIndex == 0) Color(0xFFAAAAAA) else AccentAmber,
                    fontSize = 11.sp,
                    modifier = Modifier.width(56.dp)
                )
                Slider(
                    value = state.evIndex.toFloat(),
                    onValueChange = { onEvChange(it.toInt()) },
                    valueRange = state.evMinIndex.toFloat()..state.evMaxIndex.toFloat(),
                    colors = SliderDefaults.colors(
                        thumbColor = AccentAmber,
                        activeTrackColor = AccentAmber,
                        inactiveTrackColor = Color(0xFF3A3A3A)
                    ),
                    modifier = Modifier.weight(1f)
                )
            }

            // Mode strip: HDR+ | Night
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp),
                horizontalArrangement = Arrangement.Center
            ) {
                CaptureMode.entries.forEach { mode ->
                    val selected = state.captureMode == mode
                    Text(
                        text = mode.label.uppercase(Locale.US),
                        color = if (selected) AccentAmber else Color(0xFF9E9E9E),
                        fontSize = 13.sp,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                        modifier = Modifier
                            .clip(RoundedCornerShape(50))
                            .clickable { onSelectMode(mode) }
                            .padding(horizontal = 18.dp, vertical = 6.dp)
                    )
                }
            }

            // Bottom shutter row
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 28.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                // Gallery / last photo button with non-blocking background processing indicator
                Box(modifier = Modifier.size(52.dp)) {
                    IconButton(
                        onClick = {
                            val targetUri: Uri? = state.lastSavedUri
                            val intent = if (targetUri != null) {
                                Intent(Intent.ACTION_VIEW).apply {
                                    setDataAndType(targetUri, "image/jpeg")
                                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                }
                            } else {
                                Intent(Intent.ACTION_VIEW).apply { type = "image/*" }
                            }
                            runCatching { context.startActivity(intent) }
                        },
                        modifier = Modifier
                            .fillMaxSize()
                            .clip(CircleShape)
                            .background(GlassBg)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PhotoLibrary,
                            contentDescription = "Open Gallery",
                            tint = Color.White
                        )
                    }
                    if (state.processingQueueCount > 0) {
                        CircularProgressIndicator(
                            modifier = Modifier.fillMaxSize(),
                            strokeWidth = 2.5.dp,
                            color = AccentAmber,
                        )
                        Surface(
                            color = AccentAmber,
                            shape = CircleShape,
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .size(18.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center) {
                                Text(
                                    text = state.processingQueueCount.toString(),
                                    color = Color.Black,
                                    fontSize = 10.sp,
                                    fontWeight = FontWeight.Bold,
                                )
                            }
                        }
                    }
                }

                // Shutter button with Night/burst "Hold still" progress ring
                val shutterEnabled = !state.isCapturing && !state.isQueueFull
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .size(78.dp)
                        .clip(CircleShape)
                        .border(4.dp, if (state.isQueueFull) Color(0xFF777777) else Color.White, CircleShape)
                        .clickable(enabled = shutterEnabled) { triggerShutter() }
                ) {
                    if (state.isCapturing && state.burstTotalFrames > 0) {
                        val prog = (state.burstCurrentFrame.toFloat() / state.burstTotalFrames.toFloat()).coerceIn(0.05f, 1f)
                        CircularProgressIndicator(
                            progress = { prog },
                            modifier = Modifier.fillMaxSize(),
                            strokeWidth = 4.dp,
                            color = AccentAmber,
                            trackColor = Color.Transparent,
                        )
                    }
                    val innerColor = when {
                        state.isQueueFull -> Color(0xFF5A5A5A)
                        timerCountdown > 0 -> Color(0xFFFF8A65)
                        state.isCapturing -> AccentAmber
                        state.captureMode == CaptureMode.NIGHT -> Color(0xFFE3C565)
                        else -> Color.White
                    }
                    Box(
                        modifier = Modifier
                            .size(62.dp)
                            .clip(CircleShape)
                            .background(innerColor)
                    )
                }

                // Switch camera button
                IconButton(
                    onClick = onToggleCamera,
                    enabled = !state.isCapturing,
                    modifier = Modifier
                        .size(52.dp)
                        .clip(CircleShape)
                        .background(GlassBg)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Cameraswitch,
                        contentDescription = "Switch Camera",
                        tint = Color.White
                    )
                }
            }
        }

        // Error banner
        state.errorMessage?.let { msg ->
            Surface(
                color = Color(0xFFB3261E),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 60.dp, start = 20.dp, end = 20.dp)
                    .clickable { onDismissError() }
            ) {
                Text(
                    text = msg,
                    color = Color.White,
                    fontSize = 12.sp,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)
                )
            }
        }

        // Warm ~4500K display fill-light (screen flash) for dim front selfies.
        if (showScreenFlash) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xEEFFF1DD))
            )
        }
    }

    if (state.showSettingsSheet) {
        ModalBottomSheet(
            onDismissRequest = { onSetSettingsVisible(false) },
            containerColor = Color(0xFF181818),
            contentColor = Color.White
        ) {
            Column(modifier = Modifier.padding(horizontal = 20.dp, vertical = 8.dp)) {
                Text("Redmi17Cam Settings", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(16.dp))

                SettingToggleRow(
                    title = "Auto Lighting (HDR+ LTM)",
                    subtitle = "Keeps indoor rooms & faces bright even with backlit windows",
                    checked = state.autoLightingEnabled,
                    onCheckedChange = { onToggleAutoLighting() }
                )
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "Highlight Guard (No Pink Windows)",
                    subtitle = "Reconstructs clipped highlights to neutral white before WB",
                    checked = state.highlightGuardEnabled,
                    onCheckedChange = { onToggleHighlightGuard() }
                )
                Spacer(Modifier.height(10.dp))
                Text("Sharpness & Detail", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    DetailPreset.entries.forEach { preset ->
                        FilterChip(
                            selected = state.detailPreset == preset,
                            onClick = { onSelectDetailPreset(preset) },
                            label = { Text(preset.label) }
                        )
                    }
                }
                Spacer(Modifier.height(12.dp))
                SettingToggleRow(
                    title = "GPU Acceleration (Vulkan)",
                    subtitle = "Runs YUV chroma & luma denoise on Mali-G52 GPU (CPU fallback)",
                    checked = state.useGpuFinish,
                    onCheckedChange = { onToggleGpuFinish() }
                )
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "Save merged 16-bit DNG",
                    subtitle = "Saves pure linear merged RAW alongside JPEG (larger files)",
                    checked = state.saveDngEnabled,
                    onCheckedChange = { onToggleSaveDng() }
                )
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "Ultra HDR gain map (JPEG_R)",
                    subtitle = "Adds HDR headroom metadata for HDR displays & Google Photos",
                    checked = state.ultraHdrEnabled,
                    onCheckedChange = { onToggleUltraHdr() }
                )
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "Mirror selfies",
                    subtitle = "Save front-camera photos as previewed (off keeps text readable)",
                    checked = state.mirrorSelfieEnabled,
                    onCheckedChange = { onToggleMirrorSelfie() }
                )
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "Screen flash (front)",
                    subtitle = "Uses warm ~4500K display fill-light during dim selfies",
                    checked = state.screenFlashEnabled,
                    onCheckedChange = { onToggleScreenFlash() }
                )
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "3×3 composition grid",
                    subtitle = "Shows subtle rule-of-thirds guides in the viewfinder",
                    checked = state.showGridOverlay,
                    onCheckedChange = { onToggleGridOverlay() }
                )
                Spacer(Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text("Self-timer", color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                    FilterChip(
                        selected = state.selfTimerSeconds > 0,
                        onClick = onCycleSelfTimer,
                        label = { Text(if (state.selfTimerSeconds == 0) "Off" else "${state.selfTimerSeconds}s") }
                    )
                }
                Spacer(Modifier.height(10.dp))
                SettingToggleRow(
                    title = "Show ISP debug stats",
                    subtitle = "Displays GPU/LSC/noise/hot-pixel stats & peak RAM overlay",
                    checked = state.showDebugStats,
                    onCheckedChange = { onToggleDebugStats() }
                )
                Spacer(Modifier.height(16.dp))
                Text("Burst Frame Count", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(0 to "Auto", 4 to "4", 6 to "6", 8 to "8", 10 to "10").forEach { (valCount, label) ->
                        FilterChip(
                            selected = state.frameCountOverride == valCount,
                            onClick = { onFrameCountOverride(valCount) },
                            label = { Text(label) }
                        )
                    }
                }
                Spacer(Modifier.height(16.dp))
                Button(
                    onClick = onExportDiagnostics,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text("Export Camera Diagnostics")
                }
                Text(
                    text = "Saves sensor dump, 50 MP remosaic check, LSC & noise profile to Downloads/Redmi17Cam",
                    color = Color(0xFF9E9E9E),
                    fontSize = 11.sp,
                    modifier = Modifier.padding(top = 6.dp)
                )
                Spacer(Modifier.height(28.dp))
            }
        }
    }
}

@Composable
private fun SettingToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.Medium)
            Text(subtitle, color = Color(0xFF9E9E9E), fontSize = 12.sp)
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

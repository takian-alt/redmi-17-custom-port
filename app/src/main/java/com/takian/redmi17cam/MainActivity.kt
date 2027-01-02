package com.takian.redmi17cam

import android.Manifest
import android.content.ComponentCallbacks2
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import android.view.KeyEvent
import android.view.OrientationEventListener
import android.view.Surface
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.takian.redmi17cam.ui.CameraScreen
import com.takian.redmi17cam.ui.CameraViewModel

class MainActivity : ComponentActivity() {

    private val viewModel: CameraViewModel by viewModels()
    @Volatile private var physicalRotationDeg: Int = 0
    private var orientationListener: OrientationEventListener? = null
    private var sensorManager: SensorManager? = null
    private var accelSensor: Sensor? = null
    private var levelTiltDeg by mutableFloatStateOf(0f)
    private val accelListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            val x = event.values[0]
            val y = event.values[1]
            val z = event.values[2]
            // Ignore near-flat-on-table poses where roll angle is undefined.
            if (kotlin.math.abs(z) > 8.5f) return
            val deg = Math.toDegrees(kotlin.math.atan2(x.toDouble(), y.toDouble())).toFloat()
            val snapped = kotlin.math.round(deg / 90f) * 90f
            val delta = (deg - snapped).coerceIn(-45f, 45f)
            levelTiltDeg = levelTiltDeg * 0.7f + delta * 0.3f
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        viewModel.setPermissionGranted(granted)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // Track hardware physical orientation (0/90/180/270) with 45-degree hysteresis so landscape
        // captures rotate accurately even when HyperOS auto-rotate is turned off.
        sensorManager = getSystemService(SENSOR_SERVICE) as? SensorManager
        accelSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        orientationListener = object : OrientationEventListener(this) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return
                val snapped = ((orientation + 45) / 90 * 90) % 360
                if (snapped != physicalRotationDeg) {
                    physicalRotationDeg = snapped
                }
            }
        }

        val granted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        viewModel.setPermissionGranted(granted)
        if (!granted) {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                val state by viewModel.uiState.collectAsState()
                CameraScreen(
                    state = state,
                    onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                    onSurfaceReady = viewModel::onPreviewSurfaceReady,
                    onSurfaceDestroyed = viewModel::onPreviewSurfaceDestroyed,
                    onShutter = { viewModel.onShutterPressed(currentDisplayRotationDeg()) },
                    onToggleCamera = viewModel::toggleCamera,
                    onSelectMode = viewModel::selectCaptureMode,
                    onToggleProfile = viewModel::toggleColorProfile,
                    onCycleFlash = viewModel::cycleFlashMode,
                    onCycleFocus = viewModel::cycleFocusMode,
                    onZoomChange = viewModel::setZoomRatio,
                    onToggleAutoLighting = viewModel::toggleAutoLighting,
                    onToggleHighlightGuard = viewModel::toggleHighlightGuard,
                    onSelectDetailPreset = viewModel::setDetailPreset,
                    onToggleUltraHdr = viewModel::toggleUltraHdr,
                    onToggleSaveDng = viewModel::toggleSaveDng,
                    onToggleMirrorSelfie = viewModel::toggleMirrorSelfie,
                    onToggleScreenFlash = viewModel::toggleScreenFlash,
                    onCycleSelfTimer = viewModel::cycleSelfTimer,
                    onToggleGridOverlay = viewModel::toggleGridOverlay,
                    onToggleGpuFinish = viewModel::toggleGpuFinish,
                    onToggleDebugStats = viewModel::toggleDebugStats,
                    onExportDiagnostics = viewModel::exportDiagnostics,
                    onFrameCountOverride = viewModel::setFrameCountOverride,
                    onSetSettingsVisible = viewModel::setSettingsSheetVisible,
                    onEvChange = viewModel::setEvIndex,
                    onTapFocus = viewModel::tapToFocus,
                    onDismissError = viewModel::clearError,
                    onCenterLumaSample = viewModel::onPreviewCenterLuma,
                    onHistogramSample = viewModel::onPreviewHistogram,
                    onMotionMadSample = viewModel::onPreviewMotionMad,
                    horizonTiltDeg = levelTiltDeg,
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        orientationListener?.takeIf { it.canDetectOrientation() }?.enable()
        accelSensor?.let { sensorManager?.registerListener(accelListener, it, SensorManager.SENSOR_DELAY_UI) }
        viewModel.onResume()
    }

    override fun onPause() {
        sensorManager?.unregisterListener(accelListener)
        orientationListener?.disable()
        viewModel.onPause()
        super.onPause()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if ((keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) &&
            (event?.repeatCount ?: 0) == 0
        ) {
            viewModel.onShutterPressed(currentDisplayRotationDeg())
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            viewModel.onTrimMemory()
        }
    }

    private fun currentDisplayRotationDeg(): Int {
        if (orientationListener?.canDetectOrientation() == true) {
            return physicalRotationDeg
        }
        val rot = display?.rotation ?: Surface.ROTATION_0
        return when (rot) {
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 0
        }
    }
}

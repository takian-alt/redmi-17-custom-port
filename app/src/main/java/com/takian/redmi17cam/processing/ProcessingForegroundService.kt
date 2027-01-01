package com.takian.redmi17cam.processing

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat

/**
 * Lightweight foreground service that keeps the app process alive while
 * queued HDR+ bursts finish aligning, merging, and saving in the background.
 */
class ProcessingForegroundService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }
        val count = intent?.getIntExtra(EXTRA_COUNT, 1)?.coerceAtLeast(1) ?: 1
        val notification = buildNotification(count)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        } catch (_: Throwable) {
            // Android 12+ background start restrictions or missing notification permission:
            // keep the worker running cleanly inside the process without crashing.
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java)
            if (nm.getNotificationChannel(CHANNEL_ID) == null) {
                val ch = NotificationChannel(
                    CHANNEL_ID,
                    "HDR+ Background Processing",
                    NotificationManager.IMPORTANCE_LOW,
                ).apply {
                    description = "Shows progress while captured HDR+ photos finish saving."
                    setShowBadge(false)
                }
                nm.createNotificationChannel(ch)
            }
        }
    }

    private fun buildNotification(count: Int): Notification {
        val text = if (count == 1) "Processing 1 HDR+ photo…" else "Processing $count HDR+ photos…"
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("Redmi17Cam")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(0, 0, true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "redmi17_hdr_processing"
        private const val NOTIFICATION_ID = 1701
        private const val ACTION_UPDATE = "com.takian.redmi17cam.ACTION_UPDATE_HDR_PROGRESS"
        private const val ACTION_STOP = "com.takian.redmi17cam.ACTION_STOP_HDR_PROGRESS"
        private const val EXTRA_COUNT = "extra_pending_count"

        fun startOrUpdate(context: Context, pendingCount: Int) {
            val intent = Intent(context, ProcessingForegroundService::class.java).apply {
                action = ACTION_UPDATE
                putExtra(EXTRA_COUNT, pendingCount)
            }
            runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(intent)
                } else {
                    context.startService(intent)
                }
            }
        }

        fun stop(context: Context) {
            val intent = Intent(context, ProcessingForegroundService::class.java).apply {
                action = ACTION_STOP
            }
            runCatching { context.startService(intent) }
        }
    }
}

package com.minimappr.field.android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import androidx.core.app.NotificationCompat
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ui.FieldSoundNotificationChannel
import com.minimappr.field.ui.NotificationSoundAlert
import com.minimappr.field.ui.NotificationSpeciesSummary
import com.minimappr.field.ui.notificationChannelFor

private const val CAPTURE_NOTIFICATION_CHANNEL_ID = "field-capture"
private const val SOUND_ALERT_NOTIFICATION_CHANNEL_ID = "field-sound-alert"
private const val OPEN_APP_REQUEST_CODE = 0
private const val STOP_CAPTURE_REQUEST_CODE = 1

/**
 * Persistent notification the microphone foreground service must show.
 * During a session or solo run, once a sound is named, the title is the
 * newest one and its score and the text its short couple bearing
 * (re-posted by the service when either changes). Only sounds of a kind
 * the session reports get here; others (a human voice above all) never do.
 */
internal object FieldCaptureNotification {
    const val NOTIFICATION_ID = 4801
    private const val DRONE_ALERT_NOTIFICATION_ID = 4802
    private const val GUNSHOT_EXPLOSION_ALERT_NOTIFICATION_ID = 4803

    fun ensureChannel(context: Context) {
        val channel = NotificationChannel(
            CAPTURE_NOTIFICATION_CHANNEL_ID,
            context.getString(R.string.field_capture_notification_channel_name),
            // Low: persistent and visible, but silent (we are recording audio).
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = context.getString(R.string.field_capture_notification_channel_description)
        }
        val alertChannel = NotificationChannel(
            SOUND_ALERT_NOTIFICATION_CHANNEL_ID,
            context.getString(R.string.field_sound_alert_channel_name),
            // High: sound and heads-up. Drones and gunshots only (notificationChannelFor); birds never post here.
            NotificationManager.IMPORTANCE_HIGH,
        ).apply {
            description = context.getString(R.string.field_sound_alert_channel_description)
        }
        context.getSystemService(NotificationManager::class.java).createNotificationChannels(listOf(channel, alertChannel))
    }

    /**
     * One notification per alerting category, updated in place. [audible]
     * comes from `FieldSoundAlertPolicy`: a new event sounds, rate-limited
     * per category; other updates only refresh the text.
     */
    fun postSoundAlert(context: Context, alert: NotificationSoundAlert, audible: Boolean) {
        check(notificationChannelFor(alert.category) == FieldSoundNotificationChannel.SOUND_ALERT) { "${alert.category} does not alert" }
        val openAppIntent = PendingIntent.getActivity(context, OPEN_APP_REQUEST_CODE, Intent(context, FieldMainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val notification = NotificationCompat.Builder(context, SOUND_ALERT_NOTIFICATION_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_field_listening)
            .setContentTitle(alert.title)
            .setContentText(alert.text)
            // Whole when opened: the end of the line says what is not known.
            .setStyle(NotificationCompat.BigTextStyle().bigText(alert.text))
            .setCategory(NotificationCompat.CATEGORY_ALARM)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setSilent(!audible)
            .setAutoCancel(true)
            .setContentIntent(openAppIntent)
            .build()
        context.getSystemService(NotificationManager::class.java).notify(soundAlertNotificationId(alert.category), notification)
    }

    /** The session stopped: its drone / gunshot alerts no longer describe anything live. */
    fun cancelSoundAlerts(context: Context) {
        val manager = context.getSystemService(NotificationManager::class.java)
        manager.cancel(DRONE_ALERT_NOTIFICATION_ID)
        manager.cancel(GUNSHOT_EXPLOSION_ALERT_NOTIFICATION_ID)
    }

    private fun soundAlertNotificationId(category: FieldReportableSoundCategory): Int = when (category) {
        FieldReportableSoundCategory.BIRDS -> error("birds never alert")
        FieldReportableSoundCategory.DRONE -> DRONE_ALERT_NOTIFICATION_ID
        FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> GUNSHOT_EXPLOSION_ALERT_NOTIFICATION_ID
    }

    fun build(context: Context, newestSound: NotificationSpeciesSummary? = null): Notification {
        val openAppIntent = PendingIntent.getActivity(
            context,
            OPEN_APP_REQUEST_CODE,
            Intent(context, FieldMainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val stopCaptureIntent = PendingIntent.getService(
            context,
            STOP_CAPTURE_REQUEST_CODE,
            FieldCaptureForegroundService.stopIntent(context),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val text = newestSound?.text ?: context.getString(R.string.field_capture_notification_text)
        return NotificationCompat.Builder(context, CAPTURE_NOTIFICATION_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_field_listening)
            .setContentTitle(newestSound?.title ?: context.getString(R.string.field_capture_notification_title))
            .setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText(text))
            .setOnlyAlertOnce(true)
            .setContentIntent(openAppIntent)
            .addAction(0, context.getString(R.string.field_capture_notification_stop_action), stopCaptureIntent)
            .setOngoing(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }

    fun update(context: Context, newestSound: NotificationSpeciesSummary?) {
        context.getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, build(context, newestSound))
    }
}

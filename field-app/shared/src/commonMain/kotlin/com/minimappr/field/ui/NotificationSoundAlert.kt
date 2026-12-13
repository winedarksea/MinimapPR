package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.live.reportableSoundCategory
import com.minimappr.field.ui.live.speciesRows

/**
 * Which Android notification channel a category posts on. Birds stay on
 * the silent capture notification (a birder wants no buzz per call); a
 * drone or a gunshot is something to look up for, so it alerts.
 */
enum class FieldSoundNotificationChannel { SILENT_CAPTURE, SOUND_ALERT }

fun notificationChannelFor(category: FieldReportableSoundCategory): FieldSoundNotificationChannel = when (category) {
    FieldReportableSoundCategory.BIRDS -> FieldSoundNotificationChannel.SILENT_CAPTURE
    FieldReportableSoundCategory.DRONE, FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> FieldSoundNotificationChannel.SOUND_ALERT
}

/** One alerting category's newest sound: title = name and score, text = short bearing. */
data class NotificationSoundAlert(
    val category: FieldReportableSoundCategory,
    val title: String,
    val text: String,
    /** The newest call of the category: a different id is a new event. */
    val newestCallId: ULong?,
)

/**
 * The newest sound of each alerting category the session reports, newest
 * category first. A category the session did not select never alerts, even
 * when a model it runs for another category names one of its labels
 * (BirdNET's "Engine" in a birds-only session).
 */
fun FieldSessionPicture.soundAlerts(
    names: FieldSpeciesNameLookup,
    sessionCategories: List<FieldReportableSoundCategory>,
    configuration: FieldLiveViewConfiguration,
): List<NotificationSoundAlert> = speciesRows(names, configuration)
    .mapNotNull { row ->
        val category = row.category.reportableSoundCategory() ?: return@mapNotNull null
        if (category !in sessionCategories || notificationChannelFor(category) != FieldSoundNotificationChannel.SOUND_ALERT) return@mapNotNull null
        val score = row.latestScore?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
        NotificationSoundAlert(
            category = category,
            title = row.commonName + (score?.let { " $it" } ?: ""),
            text = row.shortBearingText ?: "heard by ${row.heardBy.joinToString()}",
            // Calls are oldest first, so the last one with this label is its newest.
            newestCallId = calls.lastOrNull { it.labelId == row.labelId }?.callId,
        )
    }
    .distinctBy { it.category }

/** What to do with one alert: nothing (same event, same words), update quietly, or sound. */
enum class FieldSoundAlertPost { NONE, SILENT_UPDATE, AUDIBLE }

/**
 * Per category: a new event (newer call) sounds unless the category
 * sounded less than [minimumAudibleIntervalMilliseconds] ago, in which case
 * it updates the notification silently; changed words alone update
 * silently. [reset] when the session stops (its notifications are cancelled).
 */
class FieldSoundAlertPolicy(private val minimumAudibleIntervalMilliseconds: Long) {
    private val postedByCategory = mutableMapOf<FieldReportableSoundCategory, NotificationSoundAlert>()
    private val lastAudibleAtMillisecondsByCategory = mutableMapOf<FieldReportableSoundCategory, Long>()

    fun decide(alert: NotificationSoundAlert, nowMilliseconds: Long): FieldSoundAlertPost {
        val posted = postedByCategory[alert.category]
        if (posted == alert) return FieldSoundAlertPost.NONE
        postedByCategory[alert.category] = alert
        val newEvent = posted == null || posted.newestCallId != alert.newestCallId
        val lastAudible = lastAudibleAtMillisecondsByCategory[alert.category]
        val quietLongEnough = lastAudible == null || nowMilliseconds - lastAudible >= minimumAudibleIntervalMilliseconds
        if (!newEvent || !quietLongEnough) return FieldSoundAlertPost.SILENT_UPDATE
        lastAudibleAtMillisecondsByCategory[alert.category] = nowMilliseconds
        return FieldSoundAlertPost.AUDIBLE
    }

    fun reset() {
        postedByCategory.clear()
        lastAudibleAtMillisecondsByCategory.clear()
    }
}

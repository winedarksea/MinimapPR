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
        )
    }
    .distinctBy { it.category }

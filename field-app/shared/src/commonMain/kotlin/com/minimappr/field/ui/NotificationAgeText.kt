package com.minimappr.field.ui

import com.minimappr.field.ui.live.LiveUserFacingText

private const val SECONDS_PER_MINUTE = 60.0
private const val SECONDS_PER_HOUR = 3_600.0
private const val NANOSECONDS_PER_SECOND = 1e9

/**
 * Coarse age wording for the lock-screen notification: "just now" under a
 * minute, then whole minutes, then whole hours. Coarse on purpose: the
 * notification is re-posted only when this text changes, so second-level
 * wording would re-post every refresh. A negative age (a picture clock just
 * behind the detection) reads as "just now".
 */
fun notificationAgeText(ageSeconds: Double): String = when {
    ageSeconds < SECONDS_PER_MINUTE -> "just now"
    ageSeconds < SECONDS_PER_HOUR -> "${(ageSeconds / SECONDS_PER_MINUTE).toInt()}${NO_BREAK_SPACE}min ago"
    else -> "${(ageSeconds / SECONDS_PER_HOUR).toInt()}${NO_BREAK_SPACE}h ago"
}

/** The summary with its age appended to the text, or with "received, time unknown" when either time is missing. */
fun NotificationSpeciesSummary.withAgeText(pictureSessionTimeNs: Long?): NotificationSpeciesSummary {
    val ageSeconds = newestCallSessionTimeNs?.let { capturedNs -> pictureSessionTimeNs?.let { nowNs -> (nowNs - capturedNs) / NANOSECONDS_PER_SECOND } }
    return copy(text = "$text · ${ageSeconds?.let(::notificationAgeText) ?: LiveUserFacingText.RECEIVED_TIME_UNKNOWN}")
}

package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.live.LiveUserFacingText
import com.minimappr.field.ui.live.headlineCall

/**
 * Notification content for the newest bird: title = species and score, text
 * = short bearing. `newestCallSessionTimeNs` lets the service word its
 * age ([withAgeText]); it moves on clock-model refits, so compare posts
 * with [rendersSameAs], not `equals`.
 */
data class NotificationSpeciesSummary(
    val title: String,
    val text: String,
    /** The call shown: always Live's `headlineCall`. */
    val callId: ULong,
    val newestCallSessionTimeNs: Long? = null,
)

/**
 * Same title and text on screen (null: the idle text). The notification re-posts only when this is
 * false: `newestCallSessionTimeNs` moves on every clock-model refit, and the
 * age it feeds is already worded into `text` by [withAgeText].
 */
fun NotificationSpeciesSummary?.rendersSameAs(other: NotificationSpeciesSummary?): Boolean = this?.title == other?.title && this?.text == other?.text

/**
 * Live's headline call ([headlineCall]) worded for the notification, or null
 * to keep the idle text. The filter that keeps voices and unnamed sounds off
 * the lock screen is the headline's own, so the two cannot disagree. A bird
 * the range model calls unlikely here is suffixed "(unusual here)".
 */
fun FieldSessionPicture.notificationSpecies(
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
): NotificationSpeciesSummary? {
    val headline = headlineCall(names, configuration, regional) ?: return null
    val score = headline.score?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    val unusualSuffix = if (headline.unusualHere) LiveUserFacingText.UNUSUAL_HERE_NOTIFICATION_SUFFIX else ""
    return NotificationSpeciesSummary(
        title = headline.commonName + (score?.let { " $it" } ?: "") + unusualSuffix,
        text = headline.shortBearingText ?: "heard by ${headline.heardBy.joinToString()}",
        callId = headline.callId,
        newestCallSessionTimeNs = headline.captureSessionTimeNs,
    )
}

/** Species confidence shown with two decimals on cards and the notification. */
internal const val SCORE_DISPLAY_DECIMALS = 2

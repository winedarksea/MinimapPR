package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.live.LiveHeadlineCall
import com.minimappr.field.ui.live.LiveUserFacingText
import com.minimappr.field.ui.live.headlineCall

/**
 * Notification content for the newest named sound: title = its name and score, text
 * = the direction in words, or who heard it. `newestCallSessionTimeNs` lets the service word its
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
 * the lock screen is the headline's own, so the two cannot disagree, and
 * neither can their marks.
 */
fun FieldServiceStatus.notificationSpecies(configuration: FieldLiveViewConfiguration): NotificationSpeciesSummary? =
    headlineCall(configuration)?.let(::notificationSpeciesOf)

internal fun notificationSpeciesOf(headline: LiveHeadlineCall): NotificationSpeciesSummary {
    val score = headline.score?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    val markSuffix = when (headline.regionalMark) {
        FieldRegionalMark.NONE -> ""
        FieldRegionalMark.UNUSUAL -> LiveUserFacingText.UNUSUAL_HERE_NOTIFICATION_SUFFIX
        FieldRegionalMark.UNCERTAIN -> LiveUserFacingText.UNCERTAIN_NOTIFICATION_SUFFIX
    }
    val reasons = LiveUserFacingText.UNCERTAIN_NOTIFICATION_REASONS.takeIf { headline.regionalMark == FieldRegionalMark.UNCERTAIN }
    val where = headline.direction?.words ?: "heard by ${headline.heardBy.joinToString()}"
    return NotificationSpeciesSummary(
        title = headline.commonName + (score?.let { " $it" } ?: "") + markSuffix,
        text = listOfNotNull(reasons, where).joinToString(" · "),
        callId = headline.callId,
        newestCallSessionTimeNs = headline.captureSessionTimeNs,
    )
}

/** Species confidence shown with two decimals on cards and the notification. */
internal const val SCORE_DISPLAY_DECIMALS = 2

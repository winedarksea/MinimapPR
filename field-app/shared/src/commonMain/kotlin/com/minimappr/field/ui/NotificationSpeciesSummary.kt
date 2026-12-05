package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalLikelihood
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.live.FieldSoundCategory
import com.minimappr.field.ui.live.LiveUserFacingText
import com.minimappr.field.ui.live.speciesRows

/**
 * Notification content for the newest bird: title = species and score, text
 * = short bearing. `newestCallSessionTimeNs` lets the service word its
 * age ([withAgeText]); it moves on clock-model refits, so compare posts
 * with [rendersSameAs], not `equals`.
 */
data class NotificationSpeciesSummary(val title: String, val text: String, val newestCallSessionTimeNs: Long? = null)

/**
 * Same title and text on screen. The notification re-posts only when this is
 * false: `newestCallSessionTimeNs` moves on every clock-model refit, and the
 * age it feeds is already worded into `text` by [withAgeText].
 */
fun NotificationSpeciesSummary.rendersSameAs(other: NotificationSpeciesSummary): Boolean = title == other.title && text == other.text

/**
 * The newest confirmed bird (taxon group Aves) for the notification, or
 * null to keep the idle text. Other sounds, and above all a human voice,
 * never reach the lock screen; nor does an unnamed label, which could be one.
 * A bird the range model calls unlikely here yields to the newest likely
 * one; shown only when no other bird was heard, suffixed "(unusual here)".
 */
fun FieldSessionPicture.notificationSpecies(
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
): NotificationSpeciesSummary? {
    val birds = speciesRows(names, configuration, regional).filter { it.category == FieldSoundCategory.BIRD && !it.isHumanVoice }
    val newestBird = birds.firstOrNull { it.regionalLikelihood != FieldRegionalLikelihood.UNLIKELY } ?: birds.firstOrNull() ?: return null
    val score = newestBird.latestScore?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    val unusualSuffix = if (newestBird.regionalLikelihood == FieldRegionalLikelihood.UNLIKELY) LiveUserFacingText.UNUSUAL_HERE_NOTIFICATION_SUFFIX else ""
    return NotificationSpeciesSummary(
        title = newestBird.commonName + (score?.let { " $it" } ?: "") + unusualSuffix,
        text = newestBird.shortBearingText ?: "heard by ${newestBird.heardBy.joinToString()}",
        newestCallSessionTimeNs = newestBird.newestCallSessionTimeNs,
    )
}

/** Species confidence shown with two decimals on cards and the notification. */
internal const val SCORE_DISPLAY_DECIMALS = 2

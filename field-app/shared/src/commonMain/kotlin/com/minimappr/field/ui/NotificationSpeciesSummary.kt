package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.live.FieldSoundCategory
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
 */
fun FieldSessionPicture.notificationSpecies(names: FieldSpeciesNameLookup, configuration: FieldLiveViewConfiguration): NotificationSpeciesSummary? {
    val newestBird = speciesRows(names, configuration).firstOrNull { it.category == FieldSoundCategory.BIRD && !it.isHumanVoice } ?: return null
    val score = newestBird.latestScore?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    return NotificationSpeciesSummary(
        title = newestBird.commonName + (score?.let { " $it" } ?: ""),
        text = newestBird.shortBearingText ?: "heard by ${newestBird.heardBy.joinToString()}",
        newestCallSessionTimeNs = newestBird.newestCallSessionTimeNs,
    )
}

/** Species confidence shown with two decimals on cards and the notification. */
internal const val SCORE_DISPLAY_DECIMALS = 2

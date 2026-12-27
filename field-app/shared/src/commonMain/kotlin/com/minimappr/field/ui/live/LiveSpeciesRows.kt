package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.ui.phoneName
import kotlin.math.abs

private const val NANOSECONDS_PER_SECOND = 1e9

/** One species heard in the session (the species cards and the sound alerts build on it). */
data class SpeciesRow(
    val labelId: UInt?,
    val commonName: String,
    /**
     * Best window score of the newest call only: it can read well below an
     * earlier call's (0.52 vs 0.92), so cards show both.
     */
    val latestScore: Float?,
    /** Best window score over every call of this species. */
    val bestScore: Float?,
    /** Host calls of this species: one per call, however many windows and phones heard it. */
    val callCount: Int,
    /** Node ids of the phones that heard any of these calls, ascending. */
    val heardByNodeIds: List<UInt>,
    /** Display names of [heardByNodeIds], same order. */
    val heardBy: List<String>,
    val newestCallId: ULong,
    /** Node ids that heard the newest call (what "heard nearby" points at). */
    val newestCallHeardByNodeIds: List<UInt>,
    /** Picture time minus the newest call's onset (or, anchorless, its first window start); null without session times. */
    val ageSeconds: Double?,
    /** Couple-bearing text for the newest call that has one (within the match window), if any. */
    val bearingText: String?,
    /** The same bearing in a few words, for the notification. */
    val shortBearingText: String?,
    val newestCallSessionTimeNs: Long?,
    val category: FieldSoundCategory,
    val isHumanVoice: Boolean,
    /** The mark of this species' best-scored call: one sure call is enough for the species not to be uncertain. */
    val regionalMark: FieldRegionalMark = FieldRegionalMark.NONE,
)

/** Picture time minus [eventSessionTimeNs], seconds; null when either is unknown. */
internal fun FieldSessionPicture.ageSecondsOf(eventSessionTimeNs: Long?): Double? =
    sessionTimeNs?.let { now -> eventSessionTimeNs?.let { (now - it) / NANOSECONDS_PER_SECOND } }

/**
 * Species rows (birds and other sounds alike), newest first, built from the
 * host's calls: a call counts once however many overlapping windows or
 * phones heard it. "Newest" follows [order]. A row sums up several calls: its
 * phones are everyone who heard the species, and its bearing is the couple
 * bearing of its newest call that has one, joined by call id (the host
 * keeps at most one per call), unless that call is more than the match
 * window older than the row's newest call. For one call's own phones and
 * bearing use [headlineCall].
 */
fun FieldSessionPicture.speciesRows(
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
    order: LiveCallOrder = LiveCallOrder.CAPTURE_TIME,
    captureTimesNs: Map<ULong, Long> = callCaptureTimesNs(),
): List<SpeciesRow> {
    val matchWindowNs = (configuration.bearingToDetectionMatchWindowSeconds * NANOSECONDS_PER_SECOND).toLong()
    val bearingsByCallId = coupleBearings.associateBy { it.callId }
    // groupBy keeps first-seen order, so rows come out by their newest call.
    return callsNewestFirst(order, captureTimesNs)
        .groupBy { it.call.labelId }
        .map { (labelId, callsOfLabel) ->
            val newest = callsOfLabel.first().call
            val newestNs = callsOfLabel.first().captureSessionTimeNs
            val bearing = callsOfLabel.firstNotNullOfOrNull { (call, _, captureNs) ->
                call.coupleBearingCallId?.let(bearingsByCallId::get)?.takeIf { withinWindow(captureNs, newestNs, matchWindowNs) }
            }
            val heardByNodeIds = callsOfLabel.flatMap { it.call.heardByNodeIds }.distinct().sorted()
            val bestScore = callsOfLabel.mapNotNull { it.call.bestScore }.maxOrNull()
            SpeciesRow(
                labelId = labelId,
                commonName = names.commonNameOrId(labelId),
                latestScore = newest.bestScore,
                bestScore = bestScore,
                callCount = callsOfLabel.size,
                heardByNodeIds = heardByNodeIds,
                heardBy = heardByNodeIds.map(::phoneName),
                newestCallId = newest.callId,
                newestCallHeardByNodeIds = newest.heardByNodeIds.distinct().sorted(),
                ageSeconds = ageSecondsOf(newestNs),
                bearingText = bearing?.let { coupleBearingText(it, configuration) },
                shortBearingText = bearing?.let { shortCoupleBearingText(it, configuration) },
                newestCallSessionTimeNs = newestNs,
                category = names.soundCategory(labelId),
                isHumanVoice = names.isHumanVoice(labelId),
                regionalMark = regional.markFor(labelId, bestScore, markedUnlikelyByAPhone = callsOfLabel.any { it.call.regionallyUnlikely }),
            )
        }
}

private fun withinWindow(bearingCallNs: Long?, newestCallNs: Long?, windowNs: Long): Boolean =
    bearingCallNs == null || newestCallNs == null || abs(bearingCallNs - newestCallNs) <= windowNs

/** "1 call", "3 calls". */
fun SpeciesRow.callCountText(): String = if (callCount == 1) "1 call" else "$callCount calls"

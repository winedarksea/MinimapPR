package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalLikelihood
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.phoneName
import kotlin.math.abs

private const val NANOSECONDS_PER_SECOND = 1e9

/** One species heard in the session (the species cards and the sound alerts build on it). */
data class SpeciesRow(
    val labelId: UInt?,
    val commonName: String,
    /**
     * Best window score of the newest call only: a faint newest call can read
     * well below an earlier clear one (0.52 vs 0.92), so cards show both.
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
    /** This phone's range-model verdict (UI-only); UNKNOWN when the check is not active. */
    val regionalLikelihood: FieldRegionalLikelihood = FieldRegionalLikelihood.UNKNOWN,
)

/**
 * A call's time: its onset, else the earliest window start among its listed
 * detections. A hop window without a Stage-1 onset gives an anchorless call
 * with no onset, but its window still has a session time, so its row can
 * still be aged and matched to a bearing.
 */
private fun FieldPictureCall.sessionTimeNs(earliestWindowStartNsByCallId: Map<ULong, Long>): Long? =
    onsetSessionTimeNs ?: earliestWindowStartNsByCallId[callId]

private fun FieldSessionPicture.earliestWindowStartNsByCallId(): Map<ULong, Long> = recentDetections
    .mapNotNull { detection -> detection.callId?.let { callId -> detection.sessionTimeNs?.let { callId to it } } }
    .groupBy({ it.first }, { it.second })
    .mapValues { (_, windowStartsNs) -> windowStartsNs.min() }

/** Every call's session time (see [sessionTimeNs]), by call id; absent when unknown. */
internal fun FieldSessionPicture.callSessionTimesNs(): Map<ULong, Long> {
    val earliestWindowStartNsByCallId = earliestWindowStartNsByCallId()
    return calls.mapNotNull { call -> call.sessionTimeNs(earliestWindowStartNsByCallId)?.let { call.callId to it } }.toMap()
}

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
): List<SpeciesRow> {
    val matchWindowNs = (configuration.bearingToDetectionMatchWindowSeconds * NANOSECONDS_PER_SECOND).toLong()
    val bearingsByCallId = coupleBearings.associateBy { it.callId }
    // groupBy keeps first-seen order, so rows come out by their newest call.
    return callsNewestFirst(order)
        .groupBy { it.call.labelId }
        .map { (labelId, callsOfLabel) ->
            val newest = callsOfLabel.first().call
            val newestNs = callsOfLabel.first().captureSessionTimeNs
            val bearing = callsOfLabel.firstNotNullOfOrNull { (call, _, captureNs) ->
                call.coupleBearingCallId?.let(bearingsByCallId::get)?.takeIf { withinWindow(captureNs, newestNs, matchWindowNs) }
            }
            val heardByNodeIds = callsOfLabel.flatMap { it.call.heardByNodeIds }.distinct().sorted()
            SpeciesRow(
                labelId = labelId,
                commonName = names.commonNameOrId(labelId),
                latestScore = newest.bestScore,
                bestScore = callsOfLabel.mapNotNull { it.call.bestScore }.maxOrNull(),
                callCount = callsOfLabel.size,
                heardByNodeIds = heardByNodeIds,
                heardBy = heardByNodeIds.map(::phoneName),
                newestCallHeardByNodeIds = newest.heardByNodeIds.distinct().sorted(),
                ageSeconds = ageSecondsOf(newestNs),
                bearingText = bearing?.let { coupleBearingText(it, configuration) },
                shortBearingText = bearing?.let { shortCoupleBearingText(it, configuration) },
                newestCallSessionTimeNs = newestNs,
                category = names.soundCategory(labelId),
                isHumanVoice = names.isHumanVoice(labelId),
                regionalLikelihood = regional.likelihoodFor(labelId),
            )
        }
}

private fun withinWindow(bearingCallNs: Long?, newestCallNs: Long?, windowNs: Long): Boolean =
    bearingCallNs == null || newestCallNs == null || abs(bearingCallNs - newestCallNs) <= windowNs

/** "1 call", "3 calls". */
fun SpeciesRow.callCountText(): String = if (callCount == 1) "1 call" else "$callCount calls"

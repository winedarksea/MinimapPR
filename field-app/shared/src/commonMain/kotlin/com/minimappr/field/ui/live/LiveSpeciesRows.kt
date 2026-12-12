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

/** One species heard in the session (the species cards and the notification's newest line build on it). */
data class SpeciesRow(
    val labelId: UInt?,
    /** The newest call's id: what the card falls back to when the scene drew nothing for this species. */
    val newestCallId: ULong,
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
 * phones heard it. "Newest" is position in `calls`, the host's log order,
 * which every phone shares and which needs no clock. A row's bearing is
 * the couple bearing of its newest call that has one, joined by call id
 * (the host keeps at most one per call), unless that call is more than the
 * match window older than the row's newest call.
 */
fun FieldSessionPicture.speciesRows(
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
): List<SpeciesRow> {
    val matchWindowNs = (configuration.bearingToDetectionMatchWindowSeconds * NANOSECONDS_PER_SECOND).toLong()
    val bearingsByCallId = coupleBearings.associateBy { it.callId }
    val earliestWindowStartNsByCallId = earliestWindowStartNsByCallId()
    return calls.withIndex()
        .groupBy { it.value.labelId }
        .map { (labelId, indexedCalls) ->
            val newestIndexed = indexedCalls.last()
            val newest = newestIndexed.value
            val newestNs = newest.sessionTimeNs(earliestWindowStartNsByCallId)
            val bearing = indexedCalls.asReversed().firstNotNullOfOrNull { (_, call) ->
                call.coupleBearingCallId?.let(bearingsByCallId::get)?.takeIf {
                    withinWindow(call.sessionTimeNs(earliestWindowStartNsByCallId), newestNs, matchWindowNs)
                }
            }
            val heardByNodeIds = indexedCalls.flatMap { it.value.heardByNodeIds }.distinct().sorted()
            newestIndexed.index to SpeciesRow(
                labelId = labelId,
                newestCallId = newest.callId,
                commonName = names.commonNameOrId(labelId),
                latestScore = newest.bestScore,
                bestScore = indexedCalls.mapNotNull { it.value.bestScore }.maxOrNull(),
                callCount = indexedCalls.size,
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
        .sortedByDescending { (newestCallIndex, _) -> newestCallIndex }
        .map { (_, row) -> row }
}

private fun withinWindow(bearingCallNs: Long?, newestCallNs: Long?, windowNs: Long): Boolean =
    bearingCallNs == null || newestCallNs == null || abs(bearingCallNs - newestCallNs) <= windowNs

/** "1 call", "3 calls". */
fun SpeciesRow.callCountText(): String = if (callCount == 1) "1 call" else "$callCount calls"

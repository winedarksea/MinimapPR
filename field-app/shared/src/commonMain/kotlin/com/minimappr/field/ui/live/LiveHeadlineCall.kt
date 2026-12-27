package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.classify.sessionSpeciesNames
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.ui.phoneName

/**
 * "What did I just hear?": one named bird call. Every field is this call's
 * own; nothing is merged from other calls of the species, unlike a
 * [SpeciesRow]. Live and the lock screen both word this value.
 */
data class LiveHeadlineCall(
    val callId: ULong,
    val labelId: UInt,
    val commonName: String,
    val score: Float?,
    /** When the call was captured; null without a session clock or before the call can be placed on it. */
    val captureSessionTimeNs: Long?,
    /** Null exactly when [captureSessionTimeNs] is: an age is never made up. */
    val ageSeconds: Double?,
    /** The phones that heard this call, ascending by node id. */
    val heardByNodeIds: List<UInt>,
    /** Display names of [heardByNodeIds], same order. */
    val heardBy: List<String>,
    /** This call's own pair bearing in words; null when it has none, even if an earlier call had one. */
    val bearingText: String?,
    /** [bearingText] could be on either side of the two phones' line. */
    val bearingFitsEitherSide: Boolean,
    /** The same bearing in a few words, for the notification. */
    val shortBearingText: String?,
    val regionalMark: FieldRegionalMark,
)

/**
 * The newest eligible bird call by capture time, or null when there is none.
 * An uncertain call is taken only when there is no other.
 * Eligible: named, and a bird. Voices and unnamed sounds (which could be a
 * voice) are left out because this reaches the lock screen; drones and
 * gunshots have their own alerts.
 */
fun FieldSessionPicture.headlineCall(
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
    captureTimesNs: Map<ULong, Long> = callCaptureTimesNs(),
): LiveHeadlineCall? {
    val namedNewestFirst = callsNewestFirst(LiveCallOrder.CAPTURE_TIME, captureTimesNs)
        .mapNotNull { namedBirdCall(it.call, it.captureSessionTimeNs, names, configuration, regional) }
    return namedNewestFirst.firstOrNull { it.regionalMark != FieldRegionalMark.UNCERTAIN } ?: namedNewestFirst.firstOrNull()
}

/** [call] as the headline would show it, or null when it is not eligible for that. */
internal fun FieldSessionPicture.namedBirdCall(
    call: FieldPictureCall,
    capturedSessionTimeNs: Long?,
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture,
): LiveHeadlineCall? {
    val labelId = call.labelId?.takeIf(names::isHeadlineEligible) ?: return null
    val captureNs = capturedSessionTimeNs?.takeIf { sessionTimeNs != null }
    val heardByNodeIds = call.heardByNodeIds.distinct().sorted()
    val bearing = coupleBearings.firstOrNull { it.callId == call.callId }
    return LiveHeadlineCall(
        callId = call.callId,
        labelId = labelId,
        commonName = names.commonNameOrId(labelId),
        score = call.bestScore,
        captureSessionTimeNs = captureNs,
        ageSeconds = ageSecondsOf(captureNs),
        heardByNodeIds = heardByNodeIds,
        heardBy = heardByNodeIds.map(::phoneName),
        bearingText = bearing?.let { coupleBearingText(it, configuration) },
        bearingFitsEitherSide = bearing?.fitsEitherSideOfTheLine(configuration) == true,
        shortBearingText = bearing?.let { shortCoupleBearingText(it, configuration) },
        regionalMark = regional.markFor(labelId, call.bestScore, call.regionallyUnlikely),
    )
}

/** The running session's headline, with the capture times the session remembers. Screen and notification both use this one. */
fun FieldServiceStatus.headlineCall(configuration: FieldLiveViewConfiguration): LiveHeadlineCall? =
    session?.picture?.headlineCall(sessionSpeciesNames(), configuration, regional, session.callCaptureTimesNs)

/** Shared with any list that must match the headline's privacy rule. */
fun FieldSpeciesNameLookup.isHeadlineEligible(labelId: UInt?): Boolean =
    soundCategory(labelId) == FieldSoundCategory.BIRD && !isHumanVoice(labelId)

/** "12 s ago", or "received, time unknown". */
fun LiveHeadlineCall.timeText(): String = ageSeconds?.let(LiveUserFacingText::age) ?: LiveUserFacingText.RECEIVED_TIME_UNKNOWN

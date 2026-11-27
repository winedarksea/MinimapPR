package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldSessionPicture
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt

private const val NANOSECONDS_PER_SECOND = 1e9
private const val DEGREES_PER_RADIAN = 180.0 / PI
private const val RIGHT_ANGLE_DEGREES = 90.0
private const val STRAIGHT_ANGLE_DEGREES = 180.0

/** One species on the live list (and the notification's newest line). */
data class SpeciesRow(
    val labelId: UInt?,
    val commonName: String,
    /** Best score within the newest call. */
    val latestScore: Float?,
    val bestScore: Float?,
    /** Host calls of this species: one per call, however many windows and phones heard it. */
    val callCount: Int,
    /** Display names of the phones that heard any of these calls. */
    val heardBy: List<String>,
    /** Picture time minus the newest call's onset (or, anchorless, its first window start); null without session times. */
    val ageSeconds: Double?,
    /** Couple-bearing text for the newest call that has one (within the match window), if any. */
    val bearingText: String?,
    /** The same bearing in a few words, for the notification. */
    val shortBearingText: String?,
    val newestCallSessionTimeNs: Long?,
    val category: FieldSoundCategory,
    val isHumanVoice: Boolean,
)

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
 * "this phone" for self, else the member's user-set name, else its tidied
 * platform name, else "partner". The one place the UI names a phone (rows,
 * plot labels, bearing wording).
 */
fun FieldSessionPicture.phoneName(nodeId: UInt): String {
    val node = nodes.firstOrNull { it.nodeId == nodeId }
    val userSetName = node?.displayName?.takeIf { it.isNotBlank() }
    return when {
        nodeId == ownNodeId -> "this phone"
        userSetName != null -> userSetName
        node != null && node.platformName.isNotBlank() -> displayPhoneModel(node.platformName)
        else -> "partner"
    }
}

/**
 * `platform_name` is the lowercased, underscored Build.MODEL (it keys the
 * per-model config tables, so it stays as is on the wire). For display:
 * "pixel_7a" → "Pixel 7a", "sm-a037f" → "SM-A037F" (dashed part numbers
 * are upper case by convention).
 */
internal fun displayPhoneModel(platformName: String): String =
    platformName.split('_').filter { it.isNotEmpty() }.joinToString(" ") { word ->
        if ('-' in word) word.uppercase() else word.replaceFirstChar { it.uppercase() }
    }

/**
 * Couple-frame bearing in words, short enough for one line on a 720 px
 * phone. θ is measured from the node_a → node_b axis, so the off-line
 * angle is θ toward B's end and 180° − θ toward A's. Mirror ambiguity is
 * stated once under the plot rather than on every row. A large σ is
 * worded "direction unclear" rather than a precise-looking angle.
 * "40° off the line, SM-A037F's end (±3°)", "along the line, past this
 * phone (±6°)", "broadside to the line (±18°)".
 */
fun FieldSessionPicture.coupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigmaDegrees = (bearing.coneSigmaRad * DEGREES_PER_RADIAN).roundToInt()
    if (bearing.hasLargeSigma(configuration)) return "direction unclear (±$sigmaDegrees°)"
    val nearer = bearing.nearerNode ?: return "broadside to the line (±$sigmaDegrees°)"
    val offLine = offLineDegrees(bearing, nearer)
    if (offLine <= configuration.alongTheLineMaximumOffLineDegrees) return "along the line, past ${phoneName(nearer)} (±$sigmaDegrees°)"
    return "$offLine° off the line, ${phoneName(nearer)}'s end (±$sigmaDegrees°)"
}

/** Notification form: "40° toward SM-A037F (±3°)", "along the line past SM-A037F (±6°)", "broadside (±18°)". */
fun FieldSessionPicture.shortCoupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigmaDegrees = (bearing.coneSigmaRad * DEGREES_PER_RADIAN).roundToInt()
    if (bearing.hasLargeSigma(configuration)) return "direction unclear (±$sigmaDegrees°)"
    val nearer = bearing.nearerNode ?: return "broadside (±$sigmaDegrees°)"
    val offLine = offLineDegrees(bearing, nearer)
    if (offLine <= configuration.alongTheLineMaximumOffLineDegrees) return "along the line past ${phoneName(nearer)} (±$sigmaDegrees°)"
    return "$offLine° toward ${phoneName(nearer)} (±$sigmaDegrees°)"
}

private fun offLineDegrees(bearing: FieldPictureCoupleBearing, nearer: UInt): Int {
    val thetaDegrees = bearing.coneAngleRad * DEGREES_PER_RADIAN
    val offLineDegrees = if (nearer == bearing.nodeB) thetaDegrees else STRAIGHT_ANGLE_DEGREES - thetaDegrees
    return offLineDegrees.coerceIn(0.0, RIGHT_ANGLE_DEGREES).roundToInt()
}

/**
 * A call's time: its onset, else the earliest window start among its listed
 * detections. A hop window without a Stage-1 onset gives an anchorless call
 * with no onset, but its window still has a session time, so its row can
 * still be aged and matched to a bearing.
 */
private fun FieldPictureCall.sessionTimeNs(earliestWindowStartNsByCallId: Map<ULong, Long>): Long? =
    onsetSessionTimeNs ?: earliestWindowStartNsByCallId[callId]

/**
 * Species rows (birds and other sounds alike), newest first, built from the
 * host's calls: a call counts once however many overlapping windows or
 * phones heard it. "Newest" is position in `calls`, the host's log order,
 * which every phone shares and which needs no clock. A row's bearing is
 * the couple bearing of its newest call that has one, joined by call id
 * (the host keeps at most one per call), unless that call is more than the
 * match window older than the row's newest call.
 */
fun FieldSessionPicture.speciesRows(names: FieldSpeciesNameLookup, configuration: FieldLiveViewConfiguration): List<SpeciesRow> {
    val matchWindowNs = (configuration.bearingToDetectionMatchWindowSeconds * NANOSECONDS_PER_SECOND).toLong()
    val bearingsByCallId = coupleBearings.associateBy { it.callId }
    val earliestWindowStartNsByCallId = recentDetections
        .mapNotNull { detection -> detection.callId?.let { callId -> detection.sessionTimeNs?.let { callId to it } } }
        .groupBy({ it.first }, { it.second })
        .mapValues { (_, windowStartsNs) -> windowStartsNs.min() }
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
            newestIndexed.index to SpeciesRow(
                labelId = labelId,
                commonName = names.commonNameOrId(labelId),
                latestScore = newest.bestScore,
                bestScore = indexedCalls.mapNotNull { it.value.bestScore }.maxOrNull(),
                callCount = indexedCalls.size,
                heardBy = indexedCalls.flatMap { it.value.heardByNodeIds }.distinct().sorted().map(::phoneName),
                ageSeconds = sessionTimeNs?.let { now -> newestNs?.let { (now - it) / NANOSECONDS_PER_SECOND } },
                bearingText = bearing?.let { coupleBearingText(it, configuration) },
                shortBearingText = bearing?.let { shortCoupleBearingText(it, configuration) },
                newestCallSessionTimeNs = newestNs,
                category = names.soundCategory(labelId),
                isHumanVoice = names.isHumanVoice(labelId),
            )
        }
        .sortedByDescending { (newestCallIndex, _) -> newestCallIndex }
        .map { (_, row) -> row }
}

private fun withinWindow(bearingCallNs: Long?, newestCallNs: Long?, windowNs: Long): Boolean =
    bearingCallNs == null || newestCallNs == null || abs(bearingCallNs - newestCallNs) <= windowNs

/** "1 call", "3 calls". */
fun SpeciesRow.callCountText(): String = if (callCount == 1) "1 call" else "$callCount calls"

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

internal const val SCORE_DISPLAY_DECIMALS = 2

package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureDetection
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
    val latestScore: Float?,
    val bestScore: Float?,
    /** Display names of the phones whose detections named this species. */
    val heardBy: List<String>,
    /** Picture time minus the newest detection's window start; null without session times. */
    val ageSeconds: Double?,
    /** Couple-bearing text for the newest matching call, if any. */
    val bearingText: String?,
    /** The same bearing in a few words, for the notification. */
    val shortBearingText: String?,
    val newestDetectionSessionTimeNs: Long?,
    val category: FieldSoundCategory,
    val isHumanVoice: Boolean,
)

/** Notification content for the newest bird: title = species and score, text = short bearing. */
data class NotificationSpeciesSummary(val title: String, val text: String)

/** "this phone" for self, else the member's platform name, else "partner". */
fun FieldSessionPicture.phoneName(nodeId: UInt): String {
    val node = nodes.firstOrNull { it.nodeId == nodeId }
    return when {
        nodeId == ownNodeId -> "this phone"
        node != null && node.platformName.isNotBlank() -> node.platformName
        else -> "partner"
    }
}

/**
 * Couple-frame bearing in words. θ is measured from the node_a → node_b
 * axis, so the off-line angle is θ toward B's end and 180° − θ toward A's.
 * A couple cannot tell which side of its line the bird is on. A large σ
 * is worded "direction unclear" rather than a precise-looking angle.
 */
fun FieldSessionPicture.coupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigmaDegrees = (bearing.coneSigmaRad * DEGREES_PER_RADIAN).roundToInt()
    if (bearing.hasLargeSigma(configuration)) return "direction unclear (±$sigmaDegrees°)"
    val nearer = bearing.nearerNode
        ?: return "broadside to the line (±$sigmaDegrees°), mirror ambiguous"
    return "${offLineDegrees(bearing, nearer)}° off the line, toward ${phoneName(nearer)}'s end (±$sigmaDegrees°), mirror ambiguous"
}

/** "40° toward pixel_7a (±3°)", "broadside (±18°)", "direction unclear (±40°)". */
fun FieldSessionPicture.shortCoupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigmaDegrees = (bearing.coneSigmaRad * DEGREES_PER_RADIAN).roundToInt()
    if (bearing.hasLargeSigma(configuration)) return "direction unclear (±$sigmaDegrees°)"
    val nearer = bearing.nearerNode ?: return "broadside (±$sigmaDegrees°)"
    return "${offLineDegrees(bearing, nearer)}° toward ${phoneName(nearer)} (±$sigmaDegrees°)"
}

private fun offLineDegrees(bearing: FieldPictureCoupleBearing, nearer: UInt): Int {
    val thetaDegrees = bearing.coneAngleRad * DEGREES_PER_RADIAN
    val offLineDegrees = if (nearer == bearing.nodeB) thetaDegrees else STRAIGHT_ANGLE_DEGREES - thetaDegrees
    return offLineDegrees.coerceIn(0.0, RIGHT_ANGLE_DEGREES).roundToInt()
}

private fun FieldPictureDetection.newestFirstKey(): Long = sessionTimeNs ?: Long.MIN_VALUE

/**
 * Species rows (birds and other sounds alike), newest first. A row's
 * bearing is the newest call-deduplicated couple bearing of the same label
 * whose call is within the match window of the row's newest detection (or
 * any bearing of that label when times are unknown).
 */
fun FieldSessionPicture.speciesRows(names: FieldSpeciesNameLookup, configuration: FieldLiveViewConfiguration): List<SpeciesRow> {
    val matchWindowNs = (configuration.bearingToDetectionMatchWindowSeconds * NANOSECONDS_PER_SECOND).toLong()
    val oneBearingPerCall = coupleBearings.withoutDuplicateCalls(configuration)
    return recentDetections
        .groupBy { it.labelId }
        .map { (labelId, detections) ->
            val newest = detections.maxBy { it.newestFirstKey() }
            val bearing = oneBearingPerCall.lastOrNull { candidate ->
                candidate.labelId == labelId && labelId != null && withinWindow(candidate.centreSessionTimeNs, newest.sessionTimeNs, matchWindowNs)
            }
            SpeciesRow(
                labelId = labelId,
                commonName = names.commonNameOrId(labelId),
                latestScore = newest.score,
                bestScore = detections.mapNotNull { it.score }.maxOrNull(),
                heardBy = detections.map { it.nodeId }.distinct().map(::phoneName),
                ageSeconds = sessionTimeNs?.let { now -> newest.sessionTimeNs?.let { (now - it) / NANOSECONDS_PER_SECOND } },
                bearingText = bearing?.let { coupleBearingText(it, configuration) },
                shortBearingText = bearing?.let { shortCoupleBearingText(it, configuration) },
                newestDetectionSessionTimeNs = newest.sessionTimeNs,
                category = names.soundCategory(labelId),
                isHumanVoice = names.isHumanVoice(labelId),
            )
        }
        .sortedByDescending { it.newestDetectionSessionTimeNs ?: Long.MIN_VALUE }
}

private fun withinWindow(bearingNs: Long?, detectionNs: Long?, windowNs: Long): Boolean =
    bearingNs == null || detectionNs == null || abs(bearingNs - detectionNs) <= windowNs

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
    )
}

internal const val SCORE_DISPLAY_DECIMALS = 2

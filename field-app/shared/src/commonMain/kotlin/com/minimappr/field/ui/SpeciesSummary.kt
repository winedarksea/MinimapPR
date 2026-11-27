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
    val newestDetectionSessionTimeNs: Long?,
)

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
 * A couple cannot tell which side of its line the bird is on.
 */
fun FieldSessionPicture.coupleBearingText(bearing: FieldPictureCoupleBearing): String {
    val sigmaDegrees = (bearing.coneSigmaRad * DEGREES_PER_RADIAN).roundToInt()
    val nearer = bearing.nearerNode
        ?: return "broadside to the line (±$sigmaDegrees°), mirror ambiguous"
    val thetaDegrees = bearing.coneAngleRad * DEGREES_PER_RADIAN
    val offLineDegrees = if (nearer == bearing.nodeB) thetaDegrees else STRAIGHT_ANGLE_DEGREES - thetaDegrees
    val clampedOffLine = offLineDegrees.coerceIn(0.0, RIGHT_ANGLE_DEGREES).roundToInt()
    return "$clampedOffLine° off the line, toward ${phoneName(nearer)}'s end (±$sigmaDegrees°), mirror ambiguous"
}

private fun FieldPictureDetection.newestFirstKey(): Long = sessionTimeNs ?: Long.MIN_VALUE

/**
 * Species rows, newest first. A row's bearing is the newest couple bearing
 * of the same label whose call is within the match window of the row's
 * newest detection (or any bearing of that label when times are unknown).
 */
fun FieldSessionPicture.speciesRows(names: FieldSpeciesNameLookup, configuration: FieldLiveViewConfiguration): List<SpeciesRow> {
    val matchWindowNs = (configuration.bearingToDetectionMatchWindowSeconds * NANOSECONDS_PER_SECOND).toLong()
    return recentDetections
        .groupBy { it.labelId }
        .map { (labelId, detections) ->
            val newest = detections.maxBy { it.newestFirstKey() }
            val bearing = coupleBearings.lastOrNull { candidate ->
                candidate.labelId == labelId && labelId != null && withinWindow(candidate.centreSessionTimeNs, newest.sessionTimeNs, matchWindowNs)
            }
            SpeciesRow(
                labelId = labelId,
                commonName = names.commonNameOrId(labelId),
                latestScore = newest.score,
                bestScore = detections.mapNotNull { it.score }.maxOrNull(),
                heardBy = detections.map { it.nodeId }.distinct().map(::phoneName),
                ageSeconds = sessionTimeNs?.let { now -> newest.sessionTimeNs?.let { (now - it) / NANOSECONDS_PER_SECOND } },
                bearingText = bearing?.let(::coupleBearingText),
                newestDetectionSessionTimeNs = newest.sessionTimeNs,
            )
        }
        .sortedByDescending { it.newestDetectionSessionTimeNs ?: Long.MIN_VALUE }
        .take(configuration.speciesListMaximumRowCount)
}

private fun withinWindow(bearingNs: Long?, detectionNs: Long?, windowNs: Long): Boolean =
    bearingNs == null || detectionNs == null || abs(bearingNs - detectionNs) <= windowNs

/** "American Robin 0.83 · 40° off the line, toward partner's end …" for the notification. */
fun SpeciesRow.notificationLine(): String {
    val score = latestScore?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    return listOfNotNull(commonName + (score?.let { " $it" } ?: ""), bearingText).joinToString(" · ")
}

internal const val SCORE_DISPLAY_DECIMALS = 2

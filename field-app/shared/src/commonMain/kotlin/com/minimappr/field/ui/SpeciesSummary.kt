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

/**
 * Notification content for the newest bird: title = species and score, text
 * = short bearing. `newestDetectionSessionTimeNs` lets the service word its
 * age ([withAgeText]) without the summary changing on every picture.
 */
data class NotificationSpeciesSummary(val title: String, val text: String, val newestDetectionSessionTimeNs: Long? = null)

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
        newestDetectionSessionTimeNs = newestBird.newestDetectionSessionTimeNs,
    )
}

internal const val SCORE_DISPLAY_DECIMALS = 2

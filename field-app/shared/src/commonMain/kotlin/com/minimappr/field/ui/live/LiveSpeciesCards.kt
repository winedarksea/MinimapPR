package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldRegionalLikelihood
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.SCORE_DISPLAY_DECIMALS
import com.minimappr.field.ui.formatDecimals
import com.minimappr.field.ui.phoneName
import kotlin.math.hypot
import kotlin.math.roundToInt

private const val SECONDS_PER_MINUTE = 60.0
private const val SECONDS_PER_HOUR = 3_600.0
/** Under this, distances keep one decimal ("1.4 m"); at or above, whole metres. */
private const val WHOLE_METRES_FROM_M = 10.0
private const val SUB_TEN_METRE_DECIMALS = 1

/** Where a sound is, worded from the best the scene could draw for it. */
sealed interface LiveSoundWhere {
    data class Position(val nearestPhoneName: String, val distanceMeters: Double, val uncertaintyMeters: Double) : LiveSoundWhere

    data class Direction(val description: String) : LiveSoundWhere

    data class HeardNearby(val phoneNames: List<String>) : LiveSoundWhere
}

/** One species card. [soundKey] links it to its shapes in the scene (tap to highlight). */
data class LiveSpeciesCard(
    val soundKey: LiveSoundKey,
    val commonName: String,
    /** Best window of the newest call. */
    val latestConfidence: Float?,
    /** Best window over all calls of this species. */
    val bestConfidence: Float?,
    val callCount: Int,
    val lastHeardAgeSeconds: Double?,
    val where: LiveSoundWhere,
    val category: FieldSoundCategory,
    /** The range model says this species is unlikely here this week: muted and listed after the others. */
    val unlikelyHere: Boolean = false,
)

/**
 * Cards in the rows' order (newest first). "Where" follows the scene: a
 * drawn position, else the pair bearing wording of the row, else a drawn
 * one-phone fan, else the phones that heard the newest call.
 */
fun FieldSessionPicture.liveSpeciesCards(rows: List<SpeciesRow>, scene: LiveSceneModel): List<LiveSpeciesCard> = rows.map { row ->
    val key = LiveSoundKey(row.labelId)
    LiveSpeciesCard(
        soundKey = key,
        commonName = row.commonName,
        latestConfidence = row.latestScore,
        bestConfidence = row.bestScore,
        callCount = row.callCount,
        lastHeardAgeSeconds = row.ageSeconds,
        where = soundWhere(key, row, scene),
        category = row.category,
        unlikelyHere = row.regionalLikelihood == FieldRegionalLikelihood.UNLIKELY,
    )
}

private fun FieldSessionPicture.soundWhere(key: LiveSoundKey, row: SpeciesRow, scene: LiveSceneModel): LiveSoundWhere {
    scene.positions.firstOrNull { it.soundKey == key }?.let { located ->
        val nearest = scene.phones.minBy { distanceM(it.position, located.position) }
        return LiveSoundWhere.Position(nearest.displayName, distanceM(nearest.position, located.position), located.horizontalUncertaintyMeters)
    }
    row.bearingText?.let { return LiveSoundWhere.Direction(it) }
    scene.directions.firstOrNull { it.soundKey == key && it.measuredByNodeIds.size == 1 }?.let { fan ->
        val from = phoneName(fan.measuredByNodeIds.single())
        val sigma = fan.sigmaRad?.radiansToRoundedDegrees()
        val description = when {
            fan.isUnclear -> "direction unclear from $from" + (sigma?.let { " (±$it°)" } ?: "")
            else -> "direction from $from (±$sigma°)"
        }
        return LiveSoundWhere.Direction(description)
    }
    return LiveSoundWhere.HeardNearby(row.newestCallHeardByNodeIds.map(::phoneName))
}

private fun distanceM(first: LiveScenePoint, second: LiveScenePoint): Double = hypot(first.xM - second.xM, first.yM - second.yM)

private fun metresText(meters: Double): String =
    if (meters >= WHOLE_METRES_FROM_M) "${meters.roundToInt()} m" else "${meters.formatDecimals(SUB_TEN_METRE_DECIMALS)} m"

/** "about 6.2 m from this phone (±1.5 m)", "40° off the line, …", "heard near this phone, Pixel 3a". */
fun LiveSoundWhere.text(): String = when (this) {
    is LiveSoundWhere.Position -> "about ${metresText(distanceMeters)} from $nearestPhoneName (±${metresText(uncertaintyMeters)})"
    is LiveSoundWhere.Direction -> description
    is LiveSoundWhere.HeardNearby -> if (phoneNames.isEmpty()) "heard nearby" else "heard near ${phoneNames.joinToString()}"
}

/** "0.92 best · 0.52 last"; one number when they read the same (or only one exists). */
fun LiveSpeciesCard.confidenceText(): String {
    val latest = latestConfidence?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    val best = bestConfidence?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS)
    return when {
        latest == null -> best ?: "-"
        best == null || best == latest -> latest
        else -> LiveUserFacingText.bestAndLastConfidence(best, latest)
    }
}

fun LiveSpeciesCard.callCountText(): String = if (callCount == 1) "1 call" else "$callCount calls"

/** "just now", "12 s ago", "3 min ago", "2 h ago"; "time unknown" before clock lock. */
fun LiveSpeciesCard.lastHeardText(): String {
    val ageSeconds = lastHeardAgeSeconds ?: return "time unknown"
    return when {
        ageSeconds < 1.0 -> "just now"
        ageSeconds < SECONDS_PER_MINUTE -> "${ageSeconds.toInt()} s ago"
        ageSeconds < SECONDS_PER_HOUR -> "${(ageSeconds / SECONDS_PER_MINUTE).toInt()} min ago"
        else -> "${(ageSeconds / SECONDS_PER_HOUR).toInt()} h ago"
    }
}

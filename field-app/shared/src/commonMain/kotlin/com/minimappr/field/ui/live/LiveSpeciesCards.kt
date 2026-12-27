package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.NO_BREAK_SPACE
import com.minimappr.field.ui.SCORE_DISPLAY_DECIMALS
import com.minimappr.field.ui.formatDecimals
import com.minimappr.field.ui.phoneName
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.roundToInt

/** A phone within this angle of a sound, seen from the phone nearest to the sound, is the way to go; one opposite it is the way to leave. */
private const val TOWARD_PHONE_MAXIMUM_ANGLE_DEGREES = 45.0
private const val STRAIGHT_ANGLE_DEGREES = 180.0

/** A "toward" or "away from" must hold over this many σ of the position. */
private const val WORDING_SIGMA_MULTIPLE = 2.0

/** Under this, distances keep one decimal ("1.4 m"); at or above, whole metres. */
private const val WHOLE_METRES_FROM_M = 10.0
private const val SUB_TEN_METRE_DECIMALS = 1

/** Where a sound is, worded from the best the scene could draw for it. */
sealed interface LiveSoundWhere {
    /** [wayFromNearestPhone]: "toward Pixel 3a"; null when no other phone lies that way, or the position is too rough to say. */
    data class Position(
        val nearestPhoneName: String,
        val distanceMeters: Double,
        val uncertaintyMeters: Double,
        val wayFromNearestPhone: String? = null,
    ) : LiveSoundWhere

    data class Direction(val direction: LiveDirectionText) : LiveSoundWhere

    data class HeardNearby(val phoneNames: List<String>) : LiveSoundWhere
}

/** One drawn shape of a species, worded, with its own last-heard time. */
data class LiveSoundLocation(
    /** The scene shape this line describes; null for the undrawn fallback line (no shape to highlight). */
    val shapeId: LiveShapeId?,
    val where: LiveSoundWhere,
    /** Age of [callId], not the species'. */
    val ageSeconds: Double?,
    /** The call [where] was determined for; null when unknown. */
    val callId: ULong?,
    /** The bird was heard again since and could not be placed: [where] is not its last call's. */
    val isLastPlaced: Boolean = false,
)

/** One species card. [soundKey] links it to its shapes in the scene (tap to highlight all of them). */
data class LiveSpeciesCard(
    val soundKey: LiveSoundKey,
    val commonName: String,
    /** Best window of the newest call. */
    val latestConfidence: Float?,
    /** Best window over all calls of this species. */
    val bestConfidence: Float?,
    val callCount: Int,
    val lastHeardAgeSeconds: Double?,
    /** What is known of the newest call, then one entry per other bird or call the scene drew for this species, newest first; never empty. */
    val locations: List<LiveSoundLocation>,
    val category: FieldSoundCategory,
    /** Anything but NONE is muted and marked in words, in its place by time. */
    val regionalMark: FieldRegionalMark = FieldRegionalMark.NONE,
)

/**
 * Cards in the rows' order (newest first). The species only groups: each
 * card lists every shape the scene drew with its key (positions, fans,
 * pair bearings, heard-nearby calls), each worded and aged on its own.
 * When none of them is the newest call's own (its bird keeps an earlier
 * place), a first line says what that call told.
 * When the scene drew none (scene caps, or no placed phone heard it), one
 * line names the placed phones that heard the newest call, claiming no shape.
 * The unlabelled row splits into one "Unidentified" card per drawn shape.
 */
fun FieldSessionPicture.liveSpeciesCards(rows: List<SpeciesRow>, scene: LiveSceneModel, configuration: FieldLiveViewConfiguration): List<LiveSpeciesCard> =
    rows.flatMap { row ->
        val labelId = row.labelId ?: return@flatMap unidentifiedCards(row, scene, configuration)
        listOf(speciesCard(row, LiveSoundKey.Species(labelId), scene, configuration))
    }

private fun FieldSessionPicture.speciesCard(row: SpeciesRow, key: LiveSoundKey, scene: LiveSceneModel, configuration: FieldLiveViewConfiguration): LiveSpeciesCard {
    val drawn = soundLocations(key, scene, configuration)
    return LiveSpeciesCard(
        soundKey = key,
        commonName = row.commonName,
        latestConfidence = row.latestScore,
        bestConfidence = row.bestScore,
        callCount = row.callCount,
        lastHeardAgeSeconds = row.ageSeconds,
        locations = if (drawn.isEmpty()) {
            val placedNodeIds = scene.phones.map { it.nodeId }.toSet()
            val heardBy = row.newestCallHeardByNodeIds.filter { it in placedNodeIds }.map(::phoneName)
            listOf(LiveSoundLocation(shapeId = null, LiveSoundWhere.HeardNearby(heardBy), row.ageSeconds, row.newestCallId))
        } else {
            withNewestCallFirst(drawn, row.newestCallId, row.newestCallHeardByNodeIds, row.ageSeconds, configuration)
        },
        category = row.category,
        regionalMark = row.regionalMark,
    )
}

/** [drawn] with the newest call's own shape first, or, without one, that call's own evidence: a pair bearing, else who heard it. */
private fun FieldSessionPicture.withNewestCallFirst(
    drawn: List<LiveSoundLocation>,
    newestCallId: ULong,
    heardByNodeIds: List<UInt>,
    ageSeconds: Double?,
    configuration: FieldLiveViewConfiguration,
): List<LiveSoundLocation> {
    val (ofNewestCall, others) = drawn.partition { it.callId == newestCallId }
    return ofNewestCall.ifEmpty {
        val where = pairDirectionWhere(newestCallId, configuration) ?: LiveSoundWhere.HeardNearby(heardByNodeIds.map(::phoneName))
        listOf(LiveSoundLocation(shapeId = null, where, ageSeconds, newestCallId))
    } + others
}

/**
 * One card per unlabelled shape, newest first, each counting only its own
 * calls. Unlabelled calls the scene drew nothing for keep the row's single
 * shape-less card.
 */
private fun FieldSessionPicture.unidentifiedCards(row: SpeciesRow, scene: LiveSceneModel, configuration: FieldLiveViewConfiguration): List<LiveSpeciesCard> {
    val shapeKeys = (scene.positions.map { it.soundKey } + scene.directions.map { it.soundKey } + scene.heardNearby.map { it.soundKey })
        .filterIsInstance<LiveSoundKey.Unidentified>()
        .distinct()
    if (shapeKeys.isEmpty()) {
        return listOf(speciesCard(row, LiveSoundKey.Unidentified(null), scene, configuration))
    }
    return shapeKeys.map { key ->
        val drawn = soundLocations(key, scene, configuration)
        val shapeCalls = calls.filter { call ->
            when (val shapeId = key.shapeId) {
                is LiveShapeId.BirdEntity -> shapeId.birdEntityId in call.birdEntityIds
                is LiveShapeId.Call -> shapeId.callId == call.callId || shapeId.callId == call.coupleBearingCallId
                null -> false
            }
        }
        val birdsPlacement = scene.placementOf(key.shapeId)
        val newestCallElsewhere = birdsPlacement?.takeIf { it.isOfAnotherCall }?.let { placement -> shapeCalls.firstOrNull { it.callId == placement.birdsNewestCallId } }
        val locations = if (newestCallElsewhere == null) {
            drawn
        } else {
            withNewestCallFirst(drawn, newestCallElsewhere.callId, newestCallElsewhere.heardByNodeIds.distinct().sorted(), scene.lastHeardAgeSecondsOf(key.shapeId), configuration)
        }
        LiveSpeciesCard(
            soundKey = key,
            commonName = LiveUserFacingText.UNIDENTIFIED_SOUND,
            latestConfidence = shapeCalls.lastOrNull()?.bestScore,
            bestConfidence = shapeCalls.mapNotNull { it.bestScore }.maxOrNull(),
            callCount = shapeCalls.size,
            lastHeardAgeSeconds = locations.firstOrNull()?.ageSeconds,
            locations = locations,
            category = row.category,
        )
    }.sortedBy { it.lastHeardAgeSeconds ?: Double.POSITIVE_INFINITY }
}

private fun LiveSceneModel.placementOf(shapeId: LiveShapeId?): LivePlacement? =
    positions.firstOrNull { it.shapeId == shapeId }?.placement ?: directions.firstOrNull { it.shapeId == shapeId }?.placement

private fun LiveSceneModel.lastHeardAgeSecondsOf(shapeId: LiveShapeId?): Double? =
    positions.firstOrNull { it.shapeId == shapeId }?.lastHeardAgeSeconds ?: directions.firstOrNull { it.shapeId == shapeId }?.lastHeardAgeSeconds

private fun FieldSessionPicture.soundLocations(key: LiveSoundKey, scene: LiveSceneModel, configuration: FieldLiveViewConfiguration): List<LiveSoundLocation> {
    val positioned = scene.positions.filter { it.soundKey == key }.mapNotNull { located ->
        scene.wherePositioned(located)?.let { placedLocation(located.shapeId, it, located.placement) }
    }
    val directed = scene.directions.filter { it.soundKey == key }.map { direction ->
        placedLocation(direction.shapeId, directionWhere(direction, configuration), direction.placement)
    }
    val heardNearby = scene.heardNearby.filter { it.soundKey == key }.groupBy { it.shapeId }.map { (shapeId, rings) ->
        LiveSoundLocation(shapeId, LiveSoundWhere.HeardNearby(rings.map { phoneName(it.nodeId) }), rings.first().lastHeardAgeSeconds, shapeId.callId)
    }
    // Stable sort: newest first, unknown ages last, position / direction / ring order within a tie.
    return (positioned + directed + heardNearby).sortedBy { it.ageSeconds ?: Double.POSITIVE_INFINITY }
}

internal fun placedLocation(shapeId: LiveShapeId, where: LiveSoundWhere, placement: LivePlacement) =
    LiveSoundLocation(shapeId, where, placement.ageSeconds, placement.callId, isLastPlaced = placement.isOfAnotherCall)

private fun FieldSessionPicture.pairDirectionWhere(callId: ULong?, configuration: FieldLiveViewConfiguration): LiveSoundWhere.Direction? =
    coupleBearings.firstOrNull { it.callId == callId }?.let { LiveSoundWhere.Direction(coupleDirectionText(it, configuration)) }

/** A pair bearing in the couple wording; a one-phone fan can only point at the picture. */
private fun FieldSessionPicture.directionWhere(direction: LiveSceneDirection, configuration: FieldLiveViewConfiguration): LiveSoundWhere.Direction {
    pairDirectionWhere((direction.shapeId as? LiveShapeId.Call)?.callId, configuration)?.let { return it }
    val from = phoneName(direction.measuredByNodeIds.first())
    val words = if (direction.isUnclear) "direction unclear from $from" else "in the direction drawn from $from"
    return LiveSoundWhere.Direction(LiveDirectionText(words, sigmaDegreesText(direction.sigmaRad)))
}

/** A drawn position from its nearest phone; null when no phone is placed (malformed scene), as there is nothing to word it from. */
internal fun LiveSceneModel.wherePositioned(located: LiveScenePosition): LiveSoundWhere.Position? {
    val nearest = phones.minByOrNull { distanceM(it.position, located.position) } ?: return null
    val distanceMeters = distanceM(nearest.position, located.position)
    val way = wayFrom(nearest, located.position, WORDING_SIGMA_MULTIPLE * located.relativeHorizontalSigmaMeters)
    return LiveSoundWhere.Position(nearest.displayName, distanceMeters, located.relativeHorizontalSigmaMeters, way)
}

/**
 * Angles between phones stay the same in a turned or mirrored scene, so this
 * never claims a compass direction or a side. Null unless it holds for every
 * place within [reachMeters] of [sound].
 */
private fun LiveSceneModel.wayFrom(nearest: LiveScenePhone, sound: LiveScenePoint, reachMeters: Double): String? {
    val reachFraction = reachMeters / distanceM(nearest.position, sound)
    if (!(reachFraction < 1.0)) return null
    val spreadDegrees = asin(reachFraction) * STRAIGHT_ANGLE_DEGREES / PI
    val angleByPhone = phones.filter { it.nodeId != nearest.nodeId && distanceM(it.position, nearest.position) > 0 }
        .associateWith { angleBetweenDegrees(nearest.position, sound, it.position) }
    val (ahead, aheadAngle) = angleByPhone.minByOrNull { it.value } ?: return null
    if (aheadAngle + spreadDegrees <= TOWARD_PHONE_MAXIMUM_ANGLE_DEGREES) return "toward ${ahead.displayName}"
    val (behind, behindAngle) = angleByPhone.maxBy { it.value }
    return if (behindAngle - spreadDegrees >= STRAIGHT_ANGLE_DEGREES - TOWARD_PHONE_MAXIMUM_ANGLE_DEGREES) "away from ${behind.displayName}" else null
}

/** At [from], between the ways to [first] and [second]. */
private fun angleBetweenDegrees(from: LiveScenePoint, first: LiveScenePoint, second: LiveScenePoint): Double {
    val (firstX, firstY) = first.xM - from.xM to first.yM - from.yM
    val (secondX, secondY) = second.xM - from.xM to second.yM - from.yM
    return atan2(abs(firstX * secondY - firstY * secondX), firstX * secondX + firstY * secondY) * STRAIGHT_ANGLE_DEGREES / PI
}

private fun distanceM(first: LiveScenePoint, second: LiveScenePoint): Double = hypot(first.xM - second.xM, first.yM - second.yM)

private fun metresText(meters: Double): String =
    if (meters >= WHOLE_METRES_FROM_M) "${meters.roundToInt()}${NO_BREAK_SPACE}m" else "${meters.formatDecimals(SUB_TEN_METRE_DECIMALS)}${NO_BREAK_SPACE}m"

/** "about 6.2 m from this phone, toward Pixel 3a", "nearer Pixel 3a than this one, either side of the line", "heard by this phone, Pixel 3a". */
fun LiveSoundWhere.text(): String = when (this) {
    is LiveSoundWhere.Position -> listOfNotNull("about ${metresText(distanceMeters)} from $nearestPhoneName", wayFromNearestPhone).joinToString()
    is LiveSoundWhere.Direction -> direction.words
    is LiveSoundWhere.HeardNearby -> if (phoneNames.isEmpty()) "heard nearby" else "heard by ${phoneNames.joinToString()}"
}

/** [text] with the angle and the uncertainty: "…, toward Pixel 3a (±1.5 m)", "…, either side of the line (40° off the line, ±3°)". */
private fun LiveSoundWhere.detailText(): String {
    val numbers = when (this) {
        is LiveSoundWhere.Position -> "±${metresText(uncertaintyMeters)}"
        is LiveSoundWhere.Direction -> direction.numbers
        is LiveSoundWhere.HeardNearby -> null
    }
    return text() + (numbers?.let { " ($it)" } ?: "")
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
fun LiveSpeciesCard.lastHeardText(): String = lastHeardAgeText(lastHeardAgeSeconds)

/** "last placed 58 s ago, about 6.2 m from this phone" when the bird was heard again since, else the place and its age. */
fun LiveSoundLocation.text(): String = withAge(where.text())

/** [text] with the numbers. */
fun LiveSoundLocation.detailText(): String = withAge(where.detailText())

private fun LiveSoundLocation.withAge(place: String): String =
    if (isLastPlaced) LiveUserFacingText.lastPlaced(ageSeconds?.let(LiveUserFacingText::age), place) else "$place · ${lastHeardAgeText(ageSeconds)}"

private fun lastHeardAgeText(lastHeardAgeSeconds: Double?): String = lastHeardAgeSeconds?.let(LiveUserFacingText::age) ?: "time unknown"

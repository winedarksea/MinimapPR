package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin

/** A point in the couple frame (metres): origin at the midpoint, x along A → B, y left of A→B. */
data class CouplePlotPoint(val xM: Double, val yM: Double)

/**
 * One mirrored cone to draw: θ about the A → B axis, σ, its hyperbola
 * branch (y ≥ 0) and its age rank (0 = newest). A large-σ cone is drawn as
 * a dashed ray with no wedge; only the newest carries a species label.
 */
data class PlotCone(
    val coneAngleRad: Double,
    val coneSigmaRad: Double,
    val hyperbola: List<CouplePlotPoint>,
    val ageRank: Int,
    val hasLargeSigma: Boolean,
    val newestSpeciesLabel: String?,
)

/**
 * Everything the relative plot draws, already in the couple frame. node A
 * is the lower node id (the core's convention), so θ and the hyperbola
 * points need no re-orientation.
 */
data class RelativePlotModel(
    val nodeA: UInt,
    val nodeB: UInt,
    val baselineM: Double,
    val cones: List<PlotCone>,
    val entities: List<CouplePlotPoint>,
    val halfWidthM: Double,
    val scaleBarM: Double,
    /**
     * True when this phone is node B: the renderer negates x so this phone
     * is always the left dot, whichever id the session handed out. θ is
     * mirror-ambiguous about the baseline anyway, so a left-right flip
     * loses nothing.
     */
    val mirrorHorizontally: Boolean,
)

private const val ENTITY_EXTENT_MARGIN = 1.1
private const val NICE_STEPS = 3
private val NICE_MANTISSAS = doubleArrayOf(1.0, 2.0, 5.0)
private const val DECIMAL_BASE = 10.0

/** Largest 1/2/5 × 10^k not above [targetM]. */
fun niceScaleBarLength(targetM: Double): Double {
    require(targetM > 0) { "scale bar target must be positive" }
    val decade = DECIMAL_BASE.pow(floor(log10(targetM)))
    return (NICE_STEPS - 1 downTo 0).map { NICE_MANTISSAS[it] * decade }.first { it <= targetM }
}

/** The couple's two node ids (A = lower) when the session has exactly a pair. */
private fun FieldSessionPicture.coupleNodeIds(): Pair<UInt, UInt>? {
    coupleBearings.lastOrNull()?.let { return it.nodeA to it.nodeB }
    if (nodes.size != 2) return null
    val (first, second) = nodes.map { it.nodeId }.sorted()
    return first to second
}

private fun FieldPictureNode.eastNorth(): Pair<Double, Double>? {
    val east = eastM ?: return null
    val north = northM ?: return null
    return east to north
}

/**
 * Baseline: the newest bearing's (chirp-ranged, geometry-corrected) or
 * else the layout distance between the two nodes. Null before ranging.
 */
private fun FieldSessionPicture.baselineM(nodeA: FieldPictureNode?, nodeB: FieldPictureNode?): Double? {
    coupleBearings.lastOrNull()?.let { return it.baselineM }
    val a = nodeA?.eastNorth() ?: return null
    val b = nodeB?.eastNorth() ?: return null
    return hypot(b.first - a.first, b.second - a.second).takeIf { it > 0 }
}

/** The couple's baseline as the relative plot draws it (bearing's, else layout distance); null solo or unranged. */
fun FieldSessionPicture.coupleBaselineM(): Double? {
    val (idA, idB) = coupleNodeIds() ?: return null
    return baselineM(nodes.firstOrNull { it.nodeId == idA }, nodes.firstOrNull { it.nodeId == idB })
}

/** ENU (island layout) → couple frame, when both phones have layout positions. */
private fun enuToCoupleFrame(nodeA: FieldPictureNode?, nodeB: FieldPictureNode?): ((Double, Double) -> CouplePlotPoint)? {
    val a = nodeA?.eastNorth() ?: return null
    val b = nodeB?.eastNorth() ?: return null
    val length = hypot(b.first - a.first, b.second - a.second)
    if (length <= 0) return null
    val axisEast = (b.first - a.first) / length
    val axisNorth = (b.second - a.second) / length
    val midEast = (a.first + b.first) / 2
    val midNorth = (a.second + b.second) / 2
    return { east, north ->
        val relativeEast = east - midEast
        val relativeNorth = north - midNorth
        // y = axis rotated +90° (left of A→B), matching the core's y ≥ 0 branch side.
        CouplePlotPoint(relativeEast * axisEast + relativeNorth * axisNorth, -relativeEast * axisNorth + relativeNorth * axisEast)
    }
}

/** Null for a solo phone or a pair not yet ranged: the plot then shows only this phone. */
fun FieldSessionPicture.relativePlotModel(configuration: FieldLiveViewConfiguration, names: FieldSpeciesNameLookup): RelativePlotModel? {
    val (idA, idB) = coupleNodeIds() ?: return null
    val nodeA = nodes.firstOrNull { it.nodeId == idA }
    val nodeB = nodes.firstOrNull { it.nodeId == idB }
    val baseline = baselineM(nodeA, nodeB) ?: return null
    // The host emits at most one bearing per call, so no client-side dedupe.
    val newestBearings = coupleBearings.filter { it.nodeA == idA && it.nodeB == idB }
        .takeLast(configuration.plotMaximumCoupleBearingCount)
    val cones = newestBearings.reversed().mapIndexed { rank, bearing ->
        PlotCone(
            coneAngleRad = bearing.coneAngleRad,
            coneSigmaRad = bearing.coneSigmaRad,
            hyperbola = bearing.hyperbolaPoints.map { CouplePlotPoint(it.xM, it.yM) },
            ageRank = rank,
            hasLargeSigma = bearing.hasLargeSigma(configuration),
            newestSpeciesLabel = if (rank == 0 && bearing.labelId != null) {
                names.commonNameOrId(bearing.labelId).truncatedWithEllipsis(configuration.plotNewestBearingLabelMaximumCharacters)
            } else {
                null
            },
        )
    }
    val toCouple = enuToCoupleFrame(nodeA, nodeB)
    val entityPoints = if (toCouple == null) emptyList() else entities.mapNotNull { entity ->
        val east = entity.eastM ?: return@mapNotNull null
        val north = entity.northM ?: return@mapNotNull null
        toCouple(east, north)
    }
    val farthestEntityM = entityPoints.maxOfOrNull { max(abs(it.xM), abs(it.yM)) * ENTITY_EXTENT_MARGIN } ?: 0.0
    val halfWidth = maxOf(configuration.plotMinimumHalfWidthBaselines * baseline, configuration.plotMinimumHalfWidthMeters, farthestEntityM)
        .coerceAtMost(configuration.plotMaximumHalfWidthMeters)
    return RelativePlotModel(
        nodeA = idA,
        nodeB = idB,
        baselineM = baseline,
        cones = cones,
        entities = entityPoints,
        halfWidthM = halfWidth,
        scaleBarM = niceScaleBarLength(2 * halfWidth * configuration.scaleBarTargetFractionOfWidth),
        mirrorHorizontally = ownNodeId == idB,
    )
}

/** The σ wedge about one ray: apex at the midpoint, arc at [radiusM], y sign chooses the mirror. */
fun wedgePolygon(coneAngleRad: Double, coneSigmaRad: Double, radiusM: Double, mirrored: Boolean, arcSteps: Int): List<CouplePlotPoint> {
    val ySign = if (mirrored) -1.0 else 1.0
    val start = (coneAngleRad - coneSigmaRad).coerceAtLeast(0.0)
    val end = (coneAngleRad + coneSigmaRad).coerceAtMost(kotlin.math.PI)
    val arc = (0..arcSteps).map { step ->
        val angle = start + (end - start) * step / arcSteps
        CouplePlotPoint(radiusM * cos(angle), ySign * radiusM * sin(angle))
    }
    return listOf(CouplePlotPoint(0.0, 0.0)) + arc
}

private const val ELLIPSIS = "…"

internal fun String.truncatedWithEllipsis(maximumCharacters: Int): String =
    if (length <= maximumCharacters) this else take((maximumCharacters - ELLIPSIS.length).coerceAtLeast(1)).trimEnd() + ELLIPSIS

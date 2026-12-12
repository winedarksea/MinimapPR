package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow

private const val NICE_STEPS = 3
private val NICE_MANTISSAS = doubleArrayOf(1.0, 2.0, 5.0)
private const val DECIMAL_BASE = 10.0

/** Largest 1/2/5 × 10^k not above [targetM]. */
fun niceScaleBarLength(targetM: Double): Double {
    require(targetM > 0) { "scale bar target must be positive" }
    val decade = DECIMAL_BASE.pow(floor(log10(targetM)))
    return (NICE_STEPS - 1 downTo 0).map { NICE_MANTISSAS[it] * decade }.first { it <= targetM }
}

internal data class LiveSceneViewFit(val center: LiveScenePoint, val halfExtentMeters: Double, val scaleBarMeters: Double)

/**
 * Square view around the phones: at least a few array spans (so a lone pair
 * is not drawn edge to edge) and a minimum in metres, widened to keep every
 * drawn position's uncertainty circle inside, capped at the maximum.
 * Directions are rays to the edge, so they never widen the view.
 */
internal fun fitLiveSceneView(
    phones: List<LiveScenePhone>,
    positions: List<LiveScenePosition>,
    liveViewConfiguration: FieldLiveViewConfiguration,
    screenConfiguration: LiveScreenConfiguration,
): LiveSceneViewFit {
    val center = LiveScenePoint(
        (phones.minOf { it.position.xM } + phones.maxOf { it.position.xM }) / 2,
        (phones.minOf { it.position.yM } + phones.maxOf { it.position.yM }) / 2,
    )
    val arraySpanM = phones.flatMap { first -> phones.map { second -> hypot(first.position.xM - second.position.xM, first.position.yM - second.position.yM) } }
        .maxOrNull() ?: 0.0
    val farthestPositionM = positions.maxOfOrNull { located ->
        (max(abs(located.position.xM - center.xM), abs(located.position.yM - center.yM)) + located.relativeHorizontalSigmaMeters) *
            screenConfiguration.sceneEntityExtentMarginFactor
    } ?: 0.0
    val halfExtent = maxOf(liveViewConfiguration.plotMinimumHalfWidthBaselines * arraySpanM, liveViewConfiguration.plotMinimumHalfWidthMeters, farthestPositionM)
        .coerceAtMost(liveViewConfiguration.plotMaximumHalfWidthMeters)
    return LiveSceneViewFit(center, halfExtent, niceScaleBarLength(2 * halfExtent * liveViewConfiguration.scaleBarTargetFractionOfWidth))
}

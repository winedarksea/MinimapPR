package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import kotlin.math.PI
import kotlin.math.abs

private const val RADIANS_PER_DEGREE = PI / 180.0
private const val NANOSECONDS_PER_SECOND_DOUBLE = 1e9

/** σ above [FieldLiveViewConfiguration.largeBearingSigmaDegrees]: shown as "direction unclear", no wedge. */
fun FieldPictureCoupleBearing.hasLargeSigma(configuration: FieldLiveViewConfiguration): Boolean =
    coneSigmaRad > configuration.largeBearingSigmaDegrees * RADIANS_PER_DEGREE

/**
 * One bearing per call, original (oldest-first) order kept. Overlapping
 * classification windows report one call twice, so two same-label bearings
 * whose centres lie within the grouping window are one call; the smaller-σ
 * one stands (ties: the earlier). Bearings without a centre time or a
 * label are never merged, since nothing says they are the same call.
 */
fun List<FieldPictureCoupleBearing>.withoutDuplicateCalls(configuration: FieldLiveViewConfiguration): List<FieldPictureCoupleBearing> {
    val windowNs = (configuration.duplicateBearingGroupingWindowSeconds * NANOSECONDS_PER_SECOND_DOUBLE).toLong()
    fun sameCall(first: FieldPictureCoupleBearing, second: FieldPictureCoupleBearing): Boolean {
        val firstNs = first.centreSessionTimeNs ?: return false
        val secondNs = second.centreSessionTimeNs ?: return false
        return first.labelId != null && first.labelId == second.labelId && first.nodeA == second.nodeA &&
            first.nodeB == second.nodeB && abs(firstNs - secondNs) <= windowNs
    }
    return filterIndexed { index, bearing ->
        indices.none { otherIndex ->
            val other = this[otherIndex]
            otherIndex != index && sameCall(bearing, other) &&
                (other.coneSigmaRad < bearing.coneSigmaRad || (other.coneSigmaRad == bearing.coneSigmaRad && otherIndex < index))
        }
    }
}

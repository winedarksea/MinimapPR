package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.phoneName
import kotlin.math.PI
import kotlin.math.roundToInt

private const val RADIANS_PER_DEGREE = PI / 180.0
private const val DEGREES_PER_RADIAN = 180.0 / PI
private const val RIGHT_ANGLE_DEGREES = 90.0
private const val STRAIGHT_ANGLE_DEGREES = 180.0

/** σ above [FieldLiveViewConfiguration.largeBearingSigmaDegrees]: shown as "direction unclear", no wedge. */
fun FieldPictureCoupleBearing.hasLargeSigma(configuration: FieldLiveViewConfiguration): Boolean =
    isDirectionSigmaUnclear(coneSigmaRad, configuration)

/** The same σ test for any direction (entity bearing fans included); an unknown (null or non-finite) σ is unclear. */
internal fun isDirectionSigmaUnclear(sigmaRad: Double?, configuration: FieldLiveViewConfiguration): Boolean =
    sigmaRad == null || !sigmaRad.isFinite() || sigmaRad > configuration.largeBearingSigmaDegrees * RADIANS_PER_DEGREE

/** Null for a non-finite angle: roundToInt throws on NaN. */
internal fun Double.radiansToRoundedDegrees(): Int? = takeIf { it.isFinite() }?.let { (it * DEGREES_PER_RADIAN).roundToInt() }

/** A direction for somebody outdoors in [words]; the angle and its uncertainty are in [numbers], for the details only. */
data class LiveDirectionText(val words: String, val numbers: String?)

/** "±3°", or null when σ is unknown. */
internal fun sigmaDegreesText(sigmaRad: Double?): String? = sigmaRad?.radiansToRoundedDegrees()?.let { "±$it°" }

/**
 * What the delay between two phones proves, in words. It gives the
 * difference of the two distances and nothing else: which phone is nearer,
 * never "toward" or "away from" one, since a sound between them and one
 * beyond the nearer phone can give the same delay. Each phrase holds over
 * [FieldLiveViewConfiguration.wordingSigmaMultiple] σ of the angle.
 */
fun FieldSessionPicture.coupleDirectionText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): LiveDirectionText {
    val sigma = sigmaDegreesText(bearing.coneSigmaRad)
    val words = if (bearing.hasLargeSigma(configuration)) null else coupleDirectionWords(bearing, configuration)
    if (words == null) return LiveDirectionText("direction unclear", sigma)
    return LiveDirectionText(words, listOfNotNull("${bearing.offLineDegrees().roundToInt()}° off the line", sigma).joinToString())
}

/** Null when the uncertainty leaves nothing worth saying. */
private fun FieldSessionPicture.coupleDirectionWords(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String? {
    val offLineDegrees = bearing.offLineDegrees()
    if (!offLineDegrees.isFinite()) return null
    val spreadDegrees = configuration.wordingSigmaMultiple * bearing.coneSigmaRad * DEGREES_PER_RADIAN
    val fromStraightOutDegrees = RIGHT_ANGLE_DEGREES - offLineDegrees
    // θ is measured from the node_a → node_b axis.
    val (near, far) = if (bearing.coneAngleRad * DEGREES_PER_RADIAN < RIGHT_ANGLE_DEGREES) bearing.nodeB to bearing.nodeA else bearing.nodeA to bearing.nodeB
    return when {
        // Along the line both sides are the same direction, and only the nearer phone's end of it fits.
        offLineDegrees + spreadDegrees <= configuration.alongTheLineMaximumOffLineDegrees ->
            "at or beyond ${phoneName(near)}, straight along the line from ${phoneNameSecond(far)}"
        fromStraightOutDegrees > maxOf(spreadDegrees, configuration.asNearMinimumDegreesFromStraightOut) ->
            "nearer ${phoneName(near)} than ${phoneNameSecond(far)}, $EITHER_SIDE"
        fromStraightOutDegrees + spreadDegrees <= configuration.asNearMaximumDegreesFromStraightOut -> {
            // The same words whichever phone the noise makes the nearer one.
            val (first, second) = if (bearing.nodeA == ownNodeId) bearing.nodeB to bearing.nodeA else bearing.nodeA to bearing.nodeB
            "roughly as near to ${phoneName(first)} as to ${phoneNameSecond(second)}, $EITHER_SIDE"
        }
        else -> null
    }
}

private const val EITHER_SIDE = "either side of the line"

/** The second phone of a sentence that has named the first. */
private fun FieldSessionPicture.phoneNameSecond(nodeId: UInt): String = if (nodeId == ownNodeId) "this one" else phoneName(nodeId)

/** 0° along the line through the phones, 90° straight out from it. */
private fun FieldPictureCoupleBearing.offLineDegrees(): Double {
    val thetaDegrees = coneAngleRad * DEGREES_PER_RADIAN
    return minOf(thetaDegrees, STRAIGHT_ANGLE_DEGREES - thetaDegrees)
}

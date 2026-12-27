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
 * Which way a sound is from a pair of phones, said by the phones people can
 * see: "toward Sam's phone, left or right of the line". For the person
 * holding this phone, its own end of the line is "away from" the other one.
 * A pair without this phone needs both names.
 * θ is measured from the node_a → node_b axis, so the off-line angle is θ
 * toward B's end and 180° − θ toward A's.
 */
fun FieldSessionPicture.coupleDirectionText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): LiveDirectionText {
    val sigma = sigmaDegreesText(bearing.coneSigmaRad)
    if (bearing.hasLargeSigma(configuration)) return LiveDirectionText("direction unclear", sigma)
    val numbers = listOfNotNull("${offLineDegrees(bearing)}° off the line", sigma).joinToString()
    return LiveDirectionText(coupleDirectionWords(bearing, configuration), numbers)
}

private fun FieldSessionPicture.coupleDirectionWords(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val otherPhone = when (ownNodeId) {
        bearing.nodeA -> bearing.nodeB
        bearing.nodeB -> bearing.nodeA
        else -> null
    }
    val nearer = bearing.nearerNode
    if (nearer == null) {
        val line = if (otherPhone != null) "to ${phoneName(otherPhone)}" else "from ${phoneName(bearing.nodeA)} to ${phoneName(bearing.nodeB)}"
        return "straight out to the left or right of the line $line"
    }
    val farther = if (nearer == bearing.nodeA) bearing.nodeB else bearing.nodeA
    val way = when (otherPhone) {
        null -> "from ${phoneName(farther)} toward ${phoneName(nearer)}"
        nearer -> "toward ${phoneName(nearer)}"
        else -> "away from ${phoneName(otherPhone)}"
    }
    return if (bearing.fitsEitherSideOfTheLine(configuration)) "$way, left or right of the line" else "$way, straight along the line"
}

/**
 * Two phones hear the same delay from either side of their line. Along the
 * line the two sides are the same direction, so there is nothing to say.
 */
private fun FieldPictureCoupleBearing.fitsEitherSideOfTheLine(configuration: FieldLiveViewConfiguration): Boolean =
    offLineDegrees(this) > configuration.alongTheLineMaximumOffLineDegrees

/** 90° for a sound straight out from the line, which is nearer to neither phone. */
private fun offLineDegrees(bearing: FieldPictureCoupleBearing): Int {
    val thetaDegrees = bearing.coneAngleRad * DEGREES_PER_RADIAN
    val offLineDegrees = when (bearing.nearerNode) {
        null -> RIGHT_ANGLE_DEGREES
        bearing.nodeB -> thetaDegrees
        else -> STRAIGHT_ANGLE_DEGREES - thetaDegrees
    }
    return offLineDegrees.coerceIn(0.0, RIGHT_ANGLE_DEGREES).roundToInt()
}

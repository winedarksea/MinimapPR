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

/** " (±3°)", or nothing when σ is unknown. */
private fun sigmaSuffix(sigmaRad: Double): String = sigmaRad.radiansToRoundedDegrees()?.let { " (±$it°)" } ?: ""

/**
 * Couple-frame bearing in words, short enough for one line on a 720 px
 * phone. θ is measured from the node_a → node_b axis, so the off-line
 * angle is θ toward B's end and 180° − θ toward A's. Whether it could be on
 * either side of the line is [fitsEitherSideOfTheLine]. A large σ is
 * worded "direction unclear" rather than a precise-looking angle.
 * "40° off the line, SM-A037F's end (±3°)", "along the line, past this
 * phone (±6°)", "broadside to the line (±18°)".
 */
fun FieldSessionPicture.coupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigma = sigmaSuffix(bearing.coneSigmaRad)
    if (bearing.hasLargeSigma(configuration)) return "direction unclear$sigma"
    val nearer = bearing.nearerNode ?: return "broadside to the line$sigma"
    val offLine = offLineDegrees(bearing, nearer)
    if (offLine <= configuration.alongTheLineMaximumOffLineDegrees) return "along the line, past ${phoneName(nearer)}$sigma"
    return "$offLine° off the line, ${phoneName(nearer)}'s end$sigma"
}

/** Notification form: "40° toward SM-A037F (±3°)", "along the line past SM-A037F (±6°)", "broadside (±18°)". */
fun FieldSessionPicture.shortCoupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigma = sigmaSuffix(bearing.coneSigmaRad)
    if (bearing.hasLargeSigma(configuration)) return "direction unclear$sigma"
    val nearer = bearing.nearerNode ?: return "broadside$sigma"
    val offLine = offLineDegrees(bearing, nearer)
    if (offLine <= configuration.alongTheLineMaximumOffLineDegrees) return "along the line past ${phoneName(nearer)}$sigma"
    return "$offLine° toward ${phoneName(nearer)}$sigma"
}

/**
 * Two phones hear the same delay from either side of their line. Along the
 * line the two sides are the same direction, so there is nothing to say.
 */
internal fun FieldPictureCoupleBearing.fitsEitherSideOfTheLine(configuration: FieldLiveViewConfiguration): Boolean {
    val nearer = nearerNode
    return hasLargeSigma(configuration) || nearer == null || offLineDegrees(this, nearer) > configuration.alongTheLineMaximumOffLineDegrees
}

private fun offLineDegrees(bearing: FieldPictureCoupleBearing, nearer: UInt): Int {
    val thetaDegrees = bearing.coneAngleRad * DEGREES_PER_RADIAN
    val offLineDegrees = if (nearer == bearing.nodeB) thetaDegrees else STRAIGHT_ANGLE_DEGREES - thetaDegrees
    return offLineDegrees.coerceIn(0.0, RIGHT_ANGLE_DEGREES).roundToInt()
}

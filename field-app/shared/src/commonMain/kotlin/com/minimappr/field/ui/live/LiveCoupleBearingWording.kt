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

/** The same σ test for any direction (entity bearing fans included); an unknown σ is unclear. */
internal fun isDirectionSigmaUnclear(sigmaRad: Double?, configuration: FieldLiveViewConfiguration): Boolean =
    sigmaRad == null || sigmaRad > configuration.largeBearingSigmaDegrees * RADIANS_PER_DEGREE

internal fun Double.radiansToRoundedDegrees(): Int = (this * DEGREES_PER_RADIAN).roundToInt()

/**
 * Couple-frame bearing in words, short enough for one line on a 720 px
 * phone. θ is measured from the node_a → node_b axis, so the off-line
 * angle is θ toward B's end and 180° − θ toward A's. Mirror ambiguity is
 * stated once under the scene rather than on every card. A large σ is
 * worded "direction unclear" rather than a precise-looking angle.
 * "40° off the line, SM-A037F's end (±3°)", "along the line, past this
 * phone (±6°)", "broadside to the line (±18°)".
 */
fun FieldSessionPicture.coupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigmaDegrees = bearing.coneSigmaRad.radiansToRoundedDegrees()
    if (bearing.hasLargeSigma(configuration)) return "direction unclear (±$sigmaDegrees°)"
    val nearer = bearing.nearerNode ?: return "broadside to the line (±$sigmaDegrees°)"
    val offLine = offLineDegrees(bearing, nearer)
    if (offLine <= configuration.alongTheLineMaximumOffLineDegrees) return "along the line, past ${phoneName(nearer)} (±$sigmaDegrees°)"
    return "$offLine° off the line, ${phoneName(nearer)}'s end (±$sigmaDegrees°)"
}

/** Notification form: "40° toward SM-A037F (±3°)", "along the line past SM-A037F (±6°)", "broadside (±18°)". */
fun FieldSessionPicture.shortCoupleBearingText(bearing: FieldPictureCoupleBearing, configuration: FieldLiveViewConfiguration): String {
    val sigmaDegrees = bearing.coneSigmaRad.radiansToRoundedDegrees()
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

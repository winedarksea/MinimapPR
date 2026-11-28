package com.minimappr.field.android.classify

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * The server's `yamnet` bounded-RMS-gain profile (mean-centre, -20 dBFS
 * target, 32x cap, 0.98 peak ceiling, boost only), for the instrumented
 * test only: in a session Rust applies it inside
 * `classificationWindowPcmLeF32ForModel(.., 4)`, but this test runs without
 * a mesh device. Same rule as `minimappr-core` `apply_bounded_rms_gain`.
 */
fun conditionLikeTheYamnetServerProfile(samples: FloatArray): FloatArray {
    val mean = samples.sumOf { it.toDouble() } / samples.size
    val centred = FloatArray(samples.size) { (samples[it] - mean).toFloat() }
    val rms = sqrt(centred.sumOf { it.toDouble() * it } / centred.size) + LEVEL_EPSILON
    val peak = centred.maxOf { abs(it).toDouble() } + LEVEL_EPSILON
    val peakLimitedGain = PEAK_CEILING / peak
    val gain = maxOf(minOf(MAXIMUM_GAIN, TARGET_RMS / rms, peakLimitedGain), minOf(1.0, peakLimitedGain))
    return FloatArray(centred.size) { (centred[it] * gain).toFloat() }
}

private const val TARGET_RMS = 0.1
private const val MAXIMUM_GAIN = 32.0
private const val PEAK_CEILING = 0.98
private const val LEVEL_EPSILON = 1e-12

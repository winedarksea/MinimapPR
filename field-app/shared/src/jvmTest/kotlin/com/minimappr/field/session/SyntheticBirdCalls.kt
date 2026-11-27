package com.minimappr.field.session

import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.testsupport.FakeFieldSpeciesClassifier
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * A synthetic bird call at a point in the phones' plane (phone 0 at the
 * origin, phone 1 at (distance, 0)): the same 4-note 2.5 → 4.5 kHz sweep as
 * minimappr-ffi `tests/support/synthetic_acoustic_pair.rs` `BirdCall`.
 */
data class SyntheticBirdCall(val trueStartNs: Long, val eastM: Double, val northM: Double, val amplitude: Double = DEFAULT_AMPLITUDE) {
    fun rangeFrom(phoneEastM: Double, phoneNorthM: Double): Double = hypot(eastM - phoneEastM, northM - phoneNorthM)

    companion object {
        /** As the Rust couple test: clearly above the 0.002 p-p noise, far below the self chirp. */
        const val DEFAULT_AMPLITUDE = 0.05
    }
}

private const val BIRD_NOTE_COUNT = 4
private const val BIRD_NOTE_SPACING_S = 0.25
private const val BIRD_NOTE_DURATION_S = 0.12
private const val BIRD_SWEEP_LOW_HZ = 2_500.0
private const val BIRD_SWEEP_HIGH_HZ = 4_500.0

/** One sample of the call `offsetS` after its first note starts (0 outside the notes). */
fun birdCallSample(offsetS: Double): Double {
    val note = floor(offsetS / BIRD_NOTE_SPACING_S)
    if (note < 0 || note >= BIRD_NOTE_COUNT) return 0.0
    val t = offsetS - note * BIRD_NOTE_SPACING_S
    if (t >= BIRD_NOTE_DURATION_S) return 0.0
    val sweepRate = (BIRD_SWEEP_HIGH_HZ - BIRD_SWEEP_LOW_HZ) / BIRD_NOTE_DURATION_S
    val phase = 2 * PI * (BIRD_SWEEP_LOW_HZ * t + 0.5 * sweepRate * t * t)
    val envelope = sin(PI * t / BIRD_NOTE_DURATION_S).pow(2)
    return envelope * sin(phase)
}

/**
 * Grades a 32 kHz classifier window by content, the way BirdNET would:
 * a call is a tone in the 2.5–4.5 kHz sweep band (Goertzel bins over short
 * blocks). The session's 12–18 kHz chirps leave those bins at the noise
 * floor, so a chirp-round trigger window scores nothing.
 */
object SyntheticBirdCallBandDetector {
    private const val INPUT_SAMPLE_RATE_HZ = 32_000.0
    /** 8 ms blocks: the sweep moves about one 125 Hz bin per block. */
    private const val BLOCK_SAMPLE_COUNT = 256
    private const val BIN_SPACING_HZ = 125.0
    /** Tone amplitude estimate (2|X|/N) a call reaches; noise sits near 1e-4. */
    private const val CALL_AMPLITUDE_THRESHOLD = 0.005

    fun holdsBirdCall(samples: FloatArray): Boolean {
        val frequencies = generateSequence(BIRD_SWEEP_LOW_HZ) { it + BIN_SPACING_HZ }.takeWhile { it <= BIRD_SWEEP_HIGH_HZ }.toList()
        var block = 0
        while ((block + 1) * BLOCK_SAMPLE_COUNT <= samples.size) {
            val offset = block * BLOCK_SAMPLE_COUNT
            if (frequencies.any { toneAmplitude(samples, offset, it) >= CALL_AMPLITUDE_THRESHOLD }) return true
            block += 1
        }
        return false
    }

    private fun toneAmplitude(samples: FloatArray, offset: Int, frequencyHz: Double): Double {
        val coefficient = 2 * cos(2 * PI * frequencyHz / INPUT_SAMPLE_RATE_HZ)
        var previous = 0.0
        var beforePrevious = 0.0
        for (index in offset until offset + BLOCK_SAMPLE_COUNT) {
            val current = samples[index] + coefficient * previous - beforePrevious
            beforePrevious = previous
            previous = current
        }
        val power = previous * previous + beforePrevious * beforePrevious - coefficient * previous * beforePrevious
        return 2 * sqrt(power.coerceAtLeast(0.0)) / BLOCK_SAMPLE_COUNT
    }
}

/** A fake BirdNET that names [species] only in windows holding a synthetic call. */
fun truthGradedFakeClassifier(species: ScoredSpecies): FakeFieldSpeciesClassifier =
    FakeFieldSpeciesClassifier(scoreWindow = { samples -> if (SyntheticBirdCallBandDetector.holdsBirdCall(samples)) listOf(species) else emptyList() })

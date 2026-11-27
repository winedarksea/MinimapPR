package com.minimappr.field.android.classify

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.floor
import kotlin.math.sin
import kotlin.math.sqrt

/** Mono float PCM at its file's rate. */
class FixturePcm(val sampleRateHz: Int, val samples: FloatArray)

private const val PCM_FORMAT_TAG = 1
private const val BITS_PER_PCM16_SAMPLE = 16
private const val PCM16_FULL_SCALE = 32_768f
private const val RIFF_HEADER_BYTES = 12
private const val CHUNK_HEADER_BYTES = 8

/** Reads a 16-bit PCM WAV by walking its chunks (rate from `fmt `, not assumed). Multi-channel is averaged. */
fun readPcm16Wav(bytes: ByteArray): FixturePcm {
    val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    require(String(bytes, 0, 4) == "RIFF" && String(bytes, 8, 4) == "WAVE") { "not a RIFF/WAVE file" }
    var position = RIFF_HEADER_BYTES
    var sampleRateHz = 0
    var channelCount = 0
    while (position + CHUNK_HEADER_BYTES <= bytes.size) {
        val chunkId = String(bytes, position, 4)
        val chunkSize = buffer.getInt(position + 4)
        val body = position + CHUNK_HEADER_BYTES
        when (chunkId) {
            "fmt " -> {
                require(buffer.getShort(body).toInt() == PCM_FORMAT_TAG) { "not integer PCM" }
                channelCount = buffer.getShort(body + 2).toInt()
                sampleRateHz = buffer.getInt(body + 4)
                require(buffer.getShort(body + 14).toInt() == BITS_PER_PCM16_SAMPLE) { "not 16-bit" }
            }
            "data" -> {
                require(sampleRateHz > 0) { "data before fmt" }
                val frameCount = chunkSize / (2 * channelCount)
                val samples = FloatArray(frameCount) { frame ->
                    var sum = 0f
                    for (channel in 0 until channelCount) sum += buffer.getShort(body + 2 * (frame * channelCount + channel))
                    sum / channelCount / PCM16_FULL_SCALE
                }
                return FixturePcm(sampleRateHz, samples)
            }
        }
        // Chunks are word aligned.
        position = body + chunkSize + (chunkSize and 1)
    }
    error("no data chunk")
}

/**
 * Windowed-sinc resampler for the test fixture (48 -> 32 kHz). Same design
 * and constants as the PWA's `birdnet_input_resampler.rs` (Kaiser window,
 * held edges), evaluated directly rather than through a phase table: the
 * test runs it once per clip.
 */
fun resampleWindowedSinc(input: FloatArray, inputRateHz: Int, outputRateHz: Int): FloatArray {
    if (inputRateHz == outputRateHz) return input.copyOf()
    val cutoff = 0.5 * minOf(outputRateHz.toDouble() / inputRateHz, 1.0) * RESAMPLER_CUTOFF_FRACTION_OF_NYQUIST
    val step = inputRateHz.toDouble() / outputRateHz
    val outputLength = floor(input.size / step).toInt()
    val besselOfBeta = besselI0(RESAMPLER_KAISER_BETA)
    return FloatArray(outputLength) { outputIndex ->
        val position = outputIndex * step
        val base = floor(position).toInt()
        var weightedSum = 0.0
        var weightSum = 0.0
        for (tap in -(RESAMPLER_HALF_WIDTH_TAPS - 1)..RESAMPLER_HALF_WIDTH_TAPS) {
            val offset = tap - (position - base)
            val normalised = offset / RESAMPLER_HALF_WIDTH_TAPS
            if (normalised < -1.0 || normalised > 1.0) continue
            val window = besselI0(RESAMPLER_KAISER_BETA * sqrt(1.0 - normalised * normalised)) / besselOfBeta
            val weight = 2.0 * cutoff * normalisedSinc(2.0 * cutoff * offset) * window
            val source = (base + tap).coerceIn(0, input.size - 1)
            weightedSum += input[source] * weight
            weightSum += weight
        }
        // Unity DC gain, as the Rust resampler normalises each phase.
        (weightedSum / weightSum).toFloat()
    }
}

/** Start index of the [windowLength]-sample window with the most energy, searched at [hopLength]. */
fun loudestWindowStart(samples: FloatArray, windowLength: Int, hopLength: Int): Int {
    require(samples.size >= windowLength) { "clip shorter than one window" }
    var bestStart = 0
    var bestEnergy = -1.0
    var start = 0
    while (start + windowLength <= samples.size) {
        var energy = 0.0
        for (index in start until start + windowLength) energy += samples[index] * samples[index]
        if (energy > bestEnergy) {
            bestEnergy = energy
            bestStart = start
        }
        start += hopLength
    }
    return bestStart
}

fun rmsDbfs(samples: FloatArray): Double {
    val meanSquare = samples.sumOf { it.toDouble() * it } / samples.size
    return DECIBELS_PER_POWER_DECADE * kotlin.math.log10(meanSquare)
}

// birdnet_input_resampler.rs / field_configuration.rs values.
private const val RESAMPLER_HALF_WIDTH_TAPS = 16
private const val RESAMPLER_KAISER_BETA = 8.0
private const val RESAMPLER_CUTOFF_FRACTION_OF_NYQUIST = 0.92
private const val DECIBELS_PER_POWER_DECADE = 10.0

private fun normalisedSinc(x: Double): Double = if (kotlin.math.abs(x) < 1e-12) 1.0 else sin(PI * x) / (PI * x)

private fun besselI0(x: Double): Double {
    val halfX = x / 2.0
    var term = 1.0
    var sum = 1.0
    for (order in 1 until BESSEL_MAXIMUM_TERMS) {
        term *= (halfX / order) * (halfX / order)
        sum += term
        if (term < sum * BESSEL_TOLERANCE) break
    }
    return sum
}

private const val BESSEL_MAXIMUM_TERMS = 64
private const val BESSEL_TOLERANCE = 1e-12

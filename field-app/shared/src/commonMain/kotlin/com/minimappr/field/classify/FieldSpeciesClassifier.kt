package com.minimappr.field.classify

/**
 * One class the model scored for one window.
 *
 * [labelId] is the 0-based data-row index of the V3 label CSV, which is also
 * the model's output column (the PWA's `classIndex`, the FFI's `label_id`).
 */
data class ScoredSpecies(
    val labelId: Int,
    val commonName: String,
    val scientificName: String,
    val score: Float,
)

/**
 * Whether the classifier can run. Checked without loading the model, so a
 * phone without the pushed model shows [ModelMissing] and runs Stage 1 only.
 */
sealed interface FieldClassifierAvailability {
    /** Model files present; the session is created lazily on the first window. */
    data object ModelPresentNotLoaded : FieldClassifierAvailability

    data class Ready(val modelLoadMilliseconds: Long) : FieldClassifierAvailability

    /** `push_birdnet_model.sh` has not been run (or the files were deleted). */
    data class ModelMissing(val missingFilePaths: List<String>) : FieldClassifierAvailability

    /** Files present but unusable (truncated, wrong format, out of memory). Sticky until release. */
    data class LoadFailed(val reason: String) : FieldClassifierAvailability
}

/**
 * On-phone species classifier for one 3 s window.
 *
 * Contract: input is exactly [windowSampleCount] float samples at
 * [inputSampleRateHz] (96 000 at 32 kHz), full scale +-1. Calls are made from
 * one worker thread (`FieldClassificationWorker`), never from capture.
 * Implementations load lazily in [ensureLoaded] and free model memory in
 * [release]; a later [ensureLoaded] loads again.
 */
interface FieldSpeciesClassifier {
    val inputSampleRateHz: Int
    val windowSampleCount: Int

    /** Cheap: file-presence check plus the current load state. */
    fun currentAvailability(): FieldClassifierAvailability

    /** Loads the model if needed (slow the first time). Returns the resulting availability. */
    fun ensureLoaded(): FieldClassifierAvailability

    /**
     * Highest-scoring [rankedSpeciesCount] classes, best first. Scores are
     * the model's probabilities (BirdNET V3 applies the sigmoid in-graph).
     * Throws [IllegalStateException] unless [ensureLoaded] returned Ready.
     */
    fun classifyWindow(samples: FloatArray, rankedSpeciesCount: Int): List<ScoredSpecies>

    fun release()
}

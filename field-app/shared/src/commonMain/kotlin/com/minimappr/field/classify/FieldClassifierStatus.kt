package com.minimappr.field.classify

/**
 * Identifies one classification window on the device timeline. Passed
 * through untouched so the caller can report the result back to the FFI
 * (`ClassificationWindowReady` → `report_classification`).
 */
data class FieldClassificationWindowKey(
    /** First device (48 kHz capture) sample of the window. */
    val firstDeviceSampleIndex: Long,
    /** Window length in device samples. */
    val deviceSampleCount: Long,
)

/** One classified window, delivered on the worker thread. */
data class FieldWindowClassificationReport(
    val windowKey: FieldClassificationWindowKey,
    /** Top `rankedSpeciesCount` classes, best first, whatever their score. */
    val rankedSpecies: List<ScoredSpecies>,
    /** The subset of [rankedSpecies] at or above the report threshold: what counts as a detection. */
    val reportedSpecies: List<ScoredSpecies>,
    val inferenceMilliseconds: Double,
    /** Offer → inference start (thread handoff plus any lazy model load). */
    val queueWaitMilliseconds: Double,
)

/** Snapshot for UI, notification and dumpsys. Counts are since the worker started. */
data class FieldClassifierStatus(
    val availability: FieldClassifierAvailability = FieldClassifierAvailability.ModelPresentNotLoaded,
    /** Windows handed to the classifier thread. */
    val acceptedWindowCount: Long = 0,
    /** Windows dropped because the previous one was still being classified. */
    val droppedBusyWindowCount: Long = 0,
    /** Accepted windows skipped because the model is missing or failed to load. */
    val skippedUnavailableWindowCount: Long = 0,
    val classifiedWindowCount: Long = 0,
    /** Inference threw (bad input, runtime error); the worker keeps going. */
    val failedWindowCount: Long = 0,
    /** The window's PCM could not be fetched on the worker (evicted, device closed). */
    val pcmUnavailableWindowCount: Long = 0,
    /** Classified, but handing the result on (`report_classification`) threw. */
    val reportFailedWindowCount: Long = 0,
    val windowInFlight: Boolean = false,
    val lastInferenceMilliseconds: Double? = null,
    val maximumInferenceMilliseconds: Double? = null,
    val meanInferenceMilliseconds: Double? = null,
    val lastReport: FieldWindowClassificationReport? = null,
)

/** Stable names for events.jsonl and dumpsys (script contract). */
val FieldClassifierAvailability.wireName: String
    get() = when (this) {
        FieldClassifierAvailability.ModelPresentNotLoaded -> "model_present_not_loaded"
        is FieldClassifierAvailability.Ready -> "ready"
        is FieldClassifierAvailability.ModelMissing -> "model_missing"
        is FieldClassifierAvailability.LoadFailed -> "load_failed"
    }

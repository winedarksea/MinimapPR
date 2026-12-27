package com.minimappr.field.classify

import com.minimappr.field.models.FieldModelMemberIds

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

/** One chain member's result for one window, delivered on the worker thread. */
data class FieldWindowClassificationReport(
    val windowKey: FieldClassificationWindowKey,
    /** Top ranked classes, best first, whatever their score (session label ids of [classifierModelId]). */
    val rankedSpecies: List<ScoredSpecies>,
    /** The subset of [rankedSpecies] that passed the member's gate: what counts as a detection. */
    val reportedSpecies: List<ScoredSpecies>,
    /**
     * Species unlikely here that scored low but past the member's gate, when
     * one of them outscores every [reportedSpecies]: a detection of its own.
     */
    val uncertainSpecies: List<ScoredSpecies>,
    val inferenceMilliseconds: Double,
    /** Offer → this member's inference start (thread handoff, lazy loads and earlier members). */
    val queueWaitMilliseconds: Double,
    val memberId: String = FieldModelMemberIds.BIRDNET,
    val classifierModelId: UShort = FieldClassifierModelIds.BIRDNET,
)

/** Per chain member counters (additive to the window-level fields of [FieldClassifierStatus]). */
data class FieldChainMemberClassifierStatus(
    val memberId: String,
    val classifierModelId: UShort,
    val availability: FieldClassifierAvailability = FieldClassifierAvailability.ModelPresentNotLoaded,
    val classifiedWindowCount: Long = 0,
    /** Windows with at least one detection past the member's gate. */
    val windowsWithDetectionsCount: Long = 0,
    /** Model missing, failed to load, or (chain stage) no parent output this window. */
    val skippedUnavailableWindowCount: Long = 0,
    val failedWindowCount: Long = 0,
    val pcmUnavailableWindowCount: Long = 0,
    val reportFailedWindowCount: Long = 0,
    val lastInferenceMilliseconds: Double? = null,
    val maximumInferenceMilliseconds: Double? = null,
    val meanInferenceMilliseconds: Double? = null,
    val lastReport: FieldWindowClassificationReport? = null,
)

/**
 * Snapshot for UI, notification and dumpsys. Counts are since the worker
 * started. The top-level fields keep their single-model meaning: for the
 * default BirdNET-only chain they are exactly BirdNET's. With several
 * members they are window-level: a window counts as classified when any
 * member classified it, as failed / pcm-unavailable / report-failed when any
 * member hit that, as skipped when no member could run, and the latency is
 * the whole chain's per window. [availability] is the first plan member's.
 */
data class FieldClassifierStatus(
    val availability: FieldClassifierAvailability = FieldClassifierAvailability.ModelPresentNotLoaded,
    /** Windows handed to the classifier thread. */
    val acceptedWindowCount: Long = 0,
    /** Windows dropped because the previous one was still being classified. */
    val droppedBusyWindowCount: Long = 0,
    /** Accepted windows skipped because no member could run (models missing or failed to load). */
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
    /** The current plan's members, in run order. */
    val members: List<FieldChainMemberClassifierStatus> = emptyList(),
)

/** Stable names for events.jsonl and dumpsys (script contract). */
val FieldClassifierAvailability.wireName: String
    get() = when (this) {
        FieldClassifierAvailability.ModelPresentNotLoaded -> "model_present_not_loaded"
        is FieldClassifierAvailability.Ready -> "ready"
        is FieldClassifierAvailability.ModelMissing -> "model_missing"
        is FieldClassifierAvailability.LoadFailed -> "load_failed"
        is FieldClassifierAvailability.ParentMemberUnavailable -> "parent_member_unavailable"
        FieldClassifierAvailability.NoChainMembers -> "no_chain_members"
    }

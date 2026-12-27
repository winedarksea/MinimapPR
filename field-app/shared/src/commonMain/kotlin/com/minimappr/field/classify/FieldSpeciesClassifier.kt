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
    /**
     * Model that produced it (3 BirdNET, 4 YAMNet, 5 drone head). [labelId]
     * is a session label id in that model's label space; BirdNET ids are
     * plain CSV rows (space 0). `report_classification` needs both to agree.
     */
    val classifierModelId: UShort = FieldClassifierModelIds.BIRDNET,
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

    /** A chain stage (drone head) whose parent member (YAMNet) is not running on this phone. */
    data class ParentMemberUnavailable(val parentMemberId: String) : FieldClassifierAvailability

    /** The chain plan has no members (a joiner before it adopted the host's settings, or every member off). */
    data object NoChainMembers : FieldClassifierAvailability
}

/**
 * Lazy model lifecycle shared by every chain member. Calls come from the one
 * classifier thread; [release] frees native memory and a later
 * [ensureLoaded] loads again.
 */
interface FieldClassifierModelLifecycle {
    /** File check plus the current load state (may hash a newly seen file once, via the model store). */
    fun currentAvailability(): FieldClassifierAvailability

    /** Loads the model if needed (slow the first time). Returns the resulting availability. */
    fun ensureLoaded(): FieldClassifierAvailability

    fun release()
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
interface FieldSpeciesClassifier : FieldClassifierModelLifecycle {
    val inputSampleRateHz: Int
    val windowSampleCount: Int

    /**
     * The highest-scoring [rankedSpeciesCount] classes of each kind, best
     * first. Scores are the model's probabilities (BirdNET V3 applies the
     * sigmoid in-graph). [rowAdmission] decides before ranking, so an
     * uncertain class never takes an admitted one's place.
     * Throws [IllegalStateException] unless [ensureLoaded] returned Ready.
     */
    fun classifyWindow(samples: FloatArray, rankedSpeciesCount: Int, rowAdmission: FieldSpeciesRowAdmission): FieldWindowSpeciesRanking
}

/** One window's best classes: the [admitted] ones, and apart from them the ones refused as [uncertain]. */
data class FieldWindowSpeciesRanking(val admitted: List<ScoredSpecies>, val uncertain: List<ScoredSpecies> = emptyList())

/**
 * Which model output rows are ordinary detections in one window; the others
 * are uncertain (the session's regional species list,
 * [FieldRegionalPicture.birdnetRowAdmission]).
 */
fun interface FieldSpeciesRowAdmission {
    fun admits(row: Int, score: Float): Boolean

    companion object {
        val ALL = FieldSpeciesRowAdmission { _, _ -> true }
    }
}

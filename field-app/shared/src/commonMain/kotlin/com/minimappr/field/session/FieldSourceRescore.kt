package com.minimappr.field.session

import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldRescoreFailure

/**
 * Both copies of one rescore window as the species model's input
 * (`rescore_window_pcm_le_f32_for_model`): as heard, and with the other
 * sources' onsets noise-filled. [masked] is null when nothing is masked.
 */
class FieldRescorePcm(
    val unmasked: FloatArray,
    val masked: FloatArray?,
    /** Share of the window the masked spans covered. */
    val maskedFraction: Float,
)

/**
 * The host's ask to score one source's window on this phone (package 10:
 * per-source species). [pcmProvider] copies and resamples the window; call
 * it only off the capture thread. It may throw (window evicted, session closed).
 */
class FieldSourceRescoreRequest(
    val requestId: UInt,
    val classifierModelId: UShort,
    val pcmProvider: () -> FieldRescorePcm,
)

/** What the classifier thread made of a [FieldSourceRescoreRequest]. */
sealed interface FieldSourceRescoreResult {
    /** Ranked scores (below the report gate too: LOCO compares a label before and after masking). */
    data class Scored(val unmasked: List<ScoredSpecies>, val masked: List<ScoredSpecies>, val maskedFraction: Float) : FieldSourceRescoreResult

    data class Failed(val failure: FieldRescoreFailure) : FieldSourceRescoreResult
}

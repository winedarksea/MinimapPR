package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.ffi.FieldRescoreFailure
import com.minimappr.field.session.FieldSourceRescoreRequest
import com.minimappr.field.session.FieldSourceRescoreResult

/**
 * Runs one host rescore request (package 10: per-source species) on the
 * classifier thread with the plan's Species member for that model: the
 * window as heard and with the other sources' onsets noise-filled. Returns
 * the ranked lists ([FieldWindowClassificationReport.rankedSpecies], not the
 * gated ones): LOCO on the host compares a label's score before and after
 * masking, which needs scores under the report gate. Species uncertain here
 * stay out of it, so they never take part in naming a source.
 */
internal class FieldClassifierRescoreRunner(
    private val configuration: FieldClassifierConfiguration,
    private val birdnetRowAdmission: () -> FieldSpeciesRowAdmission,
) {
    /** [stage] is the ready Species stage for the request's model, or null when there is none. */
    fun run(request: FieldSourceRescoreRequest, stage: FieldClassifierChainStage.Species?): FieldSourceRescoreResult {
        if (stage == null) return FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE)
        // The device rescores only a species-naming model (BirdNET) and refuses
        // others in the PCM fetch; decided here so a fetch failure below can
        // only mean the window is gone.
        if (request.classifierModelId != FieldClassifierModelIds.BIRDNET) return FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE)
        val pcm = try {
            request.pcmProvider()
        } catch (windowGone: Exception) {
            return FieldSourceRescoreResult.Failed(FieldRescoreFailure.WINDOW_NOT_BUFFERED)
        }
        val admission = if (request.classifierModelId == FieldClassifierModelIds.BIRDNET) birdnetRowAdmission() else FieldSpeciesRowAdmission.ALL
        val classify = { samples: FloatArray -> stage.classifier.classifyWindow(samples, configuration.rankedSpeciesCount, admission).admitted }
        return try {
            FieldSourceRescoreResult.Scored(classify(pcm.unmasked), pcm.masked?.let(classify) ?: emptyList(), pcm.maskedFraction)
        } catch (inferenceFailure: Exception) {
            // The model could not score this window: to the host it is unavailable here.
            FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE)
        }
    }
}

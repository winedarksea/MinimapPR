package com.minimappr.field.testsupport

import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldSpeciesClassifier
import com.minimappr.field.classify.FieldSpeciesRowAdmission
import com.minimappr.field.classify.FieldWindowSpeciesRanking
import com.minimappr.field.classify.ScoredSpecies

/**
 * Scripted classifier for JVM tests (no model). [scoreWindow] maps a window
 * to its ranked species, e.g. by a marker sample; [beforeClassify] lets a
 * test hold a window in flight. Set [modelPresent] false to exercise the
 * model-missing path, [loadFailureReason] for a failed load.
 */
class FakeFieldSpeciesClassifier(
    override val inputSampleRateHz: Int = 32_000,
    override val windowSampleCount: Int = 96_000,
    var modelPresent: Boolean = true,
    var loadFailureReason: String? = null,
    private val beforeClassify: () -> Unit = {},
    private val scoreWindow: (FloatArray) -> List<ScoredSpecies> = { emptyList() },
) : FieldSpeciesClassifier {
    var loaded: Boolean = false
        private set
    var loadCount: Int = 0
        private set
    var releaseCount: Int = 0
        private set
    var classifiedWindowCount: Int = 0
        private set
    var ensureLoadedCallCount: Int = 0
        private set
    private var stickyLoadFailure: FieldClassifierAvailability.LoadFailed? = null

    override fun currentAvailability(): FieldClassifierAvailability = when {
        loaded -> FieldClassifierAvailability.Ready(modelLoadMilliseconds = 0)
        stickyLoadFailure != null -> stickyLoadFailure!!
        !modelPresent -> FieldClassifierAvailability.ModelMissing(listOf(MISSING_MODEL_PATH))
        else -> FieldClassifierAvailability.ModelPresentNotLoaded
    }

    override fun ensureLoaded(): FieldClassifierAvailability {
        ensureLoadedCallCount += 1
        if (loaded || !modelPresent || stickyLoadFailure != null) return currentAvailability()
        loadFailureReason?.let { reason -> return FieldClassifierAvailability.LoadFailed(reason).also { stickyLoadFailure = it } }
        loaded = true
        loadCount += 1
        return currentAvailability()
    }

    override fun classifyWindow(samples: FloatArray, rankedSpeciesCount: Int, rowAdmission: FieldSpeciesRowAdmission): FieldWindowSpeciesRanking {
        check(loaded) { "classifyWindow before ensureLoaded" }
        require(samples.size == windowSampleCount) { "window has ${samples.size} samples" }
        beforeClassify()
        classifiedWindowCount += 1
        val (admitted, uncertain) = scoreWindow(samples).sortedByDescending { it.score }.partition { rowAdmission.admits(it.labelId, it.score) }
        return FieldWindowSpeciesRanking(admitted.take(rankedSpeciesCount), uncertain.take(rankedSpeciesCount))
    }

    override fun release() {
        loaded = false
        stickyLoadFailure = null
        releaseCount += 1
    }

    companion object {
        const val MISSING_MODEL_PATH = "/fake/models/model.onnx"
    }
}

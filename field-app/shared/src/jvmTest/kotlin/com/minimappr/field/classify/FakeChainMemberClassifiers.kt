package com.minimappr.field.classify

/** Scripted model lifecycle for chain fakes (no ONNX): presence, sticky failure, load/release counts. */
open class FakeChainMemberModel(var modelPresent: Boolean = true, private val missingFile: String) : FieldClassifierModelLifecycle {
    var loaded: Boolean = false
        private set
    var loadCount: Int = 0
        private set
    var releaseCount: Int = 0
        private set

    override fun currentAvailability(): FieldClassifierAvailability = when {
        loaded -> FieldClassifierAvailability.Ready(modelLoadMilliseconds = 0)
        !modelPresent -> FieldClassifierAvailability.ModelMissing(listOf(missingFile))
        else -> FieldClassifierAvailability.ModelPresentNotLoaded
    }

    override fun ensureLoaded(): FieldClassifierAvailability {
        if (!loaded && modelPresent) {
            loaded = true
            loadCount += 1
        }
        return currentAvailability()
    }

    override fun release() {
        loaded = false
        releaseCount += 1
    }
}

/** YAMNet stand-in: fixed class map, scripted clip scores and embeddings; enforces the 16 kHz window length. */
class FakeSoundEventClassifier(
    private val fakeClassMap: YamnetClassMap,
    override val windowSampleCount: Int,
    private val scoreWindow: (FloatArray) -> FloatArray,
    private val embeddingsFor: (FloatArray) -> FieldEmbeddingFrames,
    modelPresent: Boolean = true,
) : FakeChainMemberModel(modelPresent, "yamnet/yamnet.onnx"), FieldSoundEventClassifier {
    override val inputSampleRateHz: Int = 16_000
    override val classMap: YamnetClassMap? get() = if (loaded) fakeClassMap else null

    override fun classifyWindow(samples: FloatArray): FieldSoundEventWindowOutput {
        check(loaded) { "classifyWindow before ensureLoaded" }
        require(samples.size == windowSampleCount) { "YAMNet window has ${samples.size} samples" }
        return FieldSoundEventWindowOutput(scoreWindow(samples), embeddingsFor(samples))
    }
}

/** Drone-head stand-in: scripted per-frame softmax rows. */
class FakeEmbeddingHeadClassifier(
    private val fakeLabels: FieldEmbeddingHeadLabels,
    private val probabilitiesFor: (FieldEmbeddingFrames) -> FloatArray,
    modelPresent: Boolean = true,
) : FakeChainMemberModel(modelPresent, "drone_head/drone_head.onnx"), FieldEmbeddingHeadClassifier {
    var framesSeen: FieldEmbeddingFrames? = null
        private set

    override val labels: FieldEmbeddingHeadLabels? get() = if (loaded) fakeLabels else null

    override fun frameProbabilities(frames: FieldEmbeddingFrames): FloatArray {
        check(loaded) { "frameProbabilities before ensureLoaded" }
        framesSeen = frames
        return probabilitiesFor(frames)
    }
}

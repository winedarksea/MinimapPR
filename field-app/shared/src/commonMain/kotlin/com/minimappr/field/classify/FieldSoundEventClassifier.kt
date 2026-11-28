package com.minimappr.field.classify

/**
 * Row-major `[frameCount, dimension]` float frames, e.g. YAMNet's per-patch
 * embeddings (one row per 0.96 s patch at a 0.48 s hop).
 */
class FieldEmbeddingFrames(val rowMajorValues: FloatArray, val frameCount: Int, val dimension: Int) {
    init {
        require(frameCount >= 0 && dimension > 0 && rowMajorValues.size == frameCount * dimension) {
            "embedding frames: ${rowMajorValues.size} values for $frameCount x $dimension"
        }
    }
}

/** One window through a YAMNet-style model: clip scores plus the frames a chain stage reads. */
class FieldSoundEventWindowOutput(
    /** Per-class score averaged over the window's patches (the server's YAMNetClassifier clip score). */
    val meanClassScores: FloatArray,
    val embeddingFrames: FieldEmbeddingFrames,
)

/**
 * Sound-event chain member (YAMNet). Input is exactly [windowSampleCount]
 * samples at [inputSampleRateHz], already resampled and gain-conditioned by
 * Rust (`classification_window_pcm_le_f32_for_model(.., 4)`).
 */
interface FieldSoundEventClassifier : FieldClassifierModelLifecycle {
    val inputSampleRateHz: Int
    val windowSampleCount: Int

    /** Class names by score column; non-null once [ensureLoaded] returned Ready. */
    val classMap: YamnetClassMap?

    /** Throws [IllegalStateException] unless loaded, [IllegalArgumentException] on a wrong-length window. */
    fun classifyWindow(samples: FloatArray): FieldSoundEventWindowOutput
}

/** Label set of an embedding head, from its metadata sidecar. */
data class FieldEmbeddingHeadLabels(val labels: List<String>, val negativeLabel: String?)

/**
 * Embedding-head chain stage (drone head): per-frame softmax rows over
 * [labels]; the clip decision (frame vote + gates) is Rust's
 * `embedding_head_clip_decision`, not this interface's job.
 */
interface FieldEmbeddingHeadClassifier : FieldClassifierModelLifecycle {
    /** Non-null once [ensureLoaded] returned Ready. */
    val labels: FieldEmbeddingHeadLabels?

    /** Row-major `[frames.frameCount, labels.size]` probabilities. */
    fun frameProbabilities(frames: FieldEmbeddingFrames): FloatArray
}

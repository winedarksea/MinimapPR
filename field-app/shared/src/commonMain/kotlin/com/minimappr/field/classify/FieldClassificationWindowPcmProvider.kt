package com.minimappr.field.classify

/**
 * The window's PCM as one chain member's model takes it:
 * `FieldMeshDevice.classificationWindowPcmLeF32ForModel(first, count, classifierModelId)`
 * decoded to floats (3: 32 kHz raw; 4: 16 kHz, Rust-resampled and
 * gain-conditioned). Called on the classifier thread only, at most once per
 * model per window; may throw (window evicted, session closed).
 */
fun interface FieldClassificationWindowPcmProvider {
    fun pcmForClassifierModel(classifierModelId: UShort): FloatArray
}

package com.minimappr.field.classify

/**
 * Classifier model ids of the shared chain registry
 * (`minimappr-core/src/classifier_chain/classifier_model_registry.rs`):
 * what `report_classification`, `classification_window_pcm_le_f32_for_model`
 * and the session settings carry. Pinned against the Rust default chain by
 * `FieldClassifierChainPlanTest`.
 */
object FieldClassifierModelIds {
    const val BIRDNET: UShort = 3u
    const val YAMNET: UShort = 4u
    const val DRONE_HEAD: UShort = 5u
}

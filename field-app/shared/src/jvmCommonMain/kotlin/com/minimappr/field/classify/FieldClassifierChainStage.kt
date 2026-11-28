package com.minimappr.field.classify

/**
 * One chain member's model, by input kind. The worker keeps one stage per
 * member id for as long as the member stays in the plan, so its model loads
 * once; the member's gates come from the plan on every window.
 */
sealed class FieldClassifierChainStage {
    abstract val model: FieldClassifierModelLifecycle

    /** BirdNET: 32 kHz window → ranked species (session label space 0). */
    class Species(val classifier: FieldSpeciesClassifier) : FieldClassifierChainStage() {
        override val model: FieldClassifierModelLifecycle get() = classifier
    }

    /** YAMNet: 16 kHz conditioned window → class scores + embeddings for its chain stages. */
    class SoundEvents(val classifier: FieldSoundEventClassifier) : FieldClassifierChainStage() {
        override val model: FieldClassifierModelLifecycle get() = classifier
    }

    /** Drone head: the parent member's embeddings → frame probabilities → Rust clip decision. */
    class EmbeddingHead(val classifier: FieldEmbeddingHeadClassifier) : FieldClassifierChainStage() {
        override val model: FieldClassifierModelLifecycle get() = classifier
    }
}

/**
 * Builds the stage for a plan member, keyed by its classifier model id.
 * Called on the classifier thread the first time a member appears in the
 * plan; must not load the model (the worker loads lazily).
 */
fun interface FieldClassifierChainStageFactory {
    fun stageFor(member: FieldClassifierChainMemberPlan): FieldClassifierChainStage
}

package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.models.FieldModelStore

/**
 * The phone's chain stages, all resolving model files through K1's
 * [FieldModelStore]. Keyed by classifier model id (the registry's 3 / 4 / 5),
 * not member id, so a renamed member still gets its backend.
 */
class AndroidFieldClassifierChainStageFactory(
    private val modelStore: FieldModelStore,
    private val configuration: FieldClassifierConfiguration,
    private val chainConfiguration: FieldClassifierChainConfiguration = FieldClassifierChainConfiguration(),
) : FieldClassifierChainStageFactory {
    override fun stageFor(member: FieldClassifierChainMemberPlan): FieldClassifierChainStage = when (member.classifierModelId) {
        FieldClassifierModelIds.BIRDNET -> FieldClassifierChainStage.Species(BirdnetV3OnnxClassifier.fromModelStore(modelStore, configuration))
        FieldClassifierModelIds.YAMNET -> FieldClassifierChainStage.SoundEvents(YamnetOnnxClassifier.fromModelStore(modelStore, configuration, chainConfiguration))
        FieldClassifierModelIds.DRONE_HEAD -> FieldClassifierChainStage.EmbeddingHead(DroneHeadOnnxClassifier.fromModelStore(modelStore, configuration))
        // Plans are built from Rust-validated chains, which name only these three.
        else -> throw IllegalArgumentException("no phone runtime for classifier model ${member.classifierModelId}")
    }
}

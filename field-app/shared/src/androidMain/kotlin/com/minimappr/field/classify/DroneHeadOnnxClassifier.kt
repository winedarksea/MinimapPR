package com.minimappr.field.classify

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.FieldModelStore
import java.io.File
import java.nio.FloatBuffer

/**
 * Drone head (`drone_head.onnx`, int8 QDQ, same bytes as the server's) on
 * ONNX Runtime CPU. Contract: input `embedding [N,1024]` (YAMNet's per-patch
 * embeddings, all patches of the window in one batch), output
 * `Identity:0 [N,labels]` softmax rows. Labels and the negative class come
 * from `drone_head.metadata.json`; the clip decision is Rust's
 * `embedding_head_clip_decision` (the server's frame vote), applied by the
 * chain runner with the member's gates.
 */
class DroneHeadOnnxClassifier(
    modelFiles: FieldChainMemberModelFiles,
    private val configuration: FieldClassifierConfiguration,
) : FieldEmbeddingHeadClassifier {
    private class LoadedModel(val session: OrtSession, val labels: FieldEmbeddingHeadLabels)

    private val lifecycle = OnnxChainMemberModelLifecycle(
        modelFiles,
        load = { files ->
            val labels = readEmbeddingHeadLabels(files.getValue(FieldModelCatalog.DRONE_HEAD_METADATA_FILE_NAME))
            LoadedModel(createOnnxSessionFromFile(files.getValue(FieldModelCatalog.DRONE_HEAD_MODEL_FILE_NAME), configuration.intraOpThreadCount), labels)
        },
        close = { it.session.close() },
    )

    override val labels: FieldEmbeddingHeadLabels? get() = lifecycle.loadedModel?.labels

    override fun currentAvailability(): FieldClassifierAvailability = lifecycle.currentAvailability()

    override fun ensureLoaded(): FieldClassifierAvailability = lifecycle.ensureLoaded()

    override fun frameProbabilities(frames: FieldEmbeddingFrames): FloatArray {
        val model = lifecycle.requireLoaded()
        require(frames.frameCount > 0) { "drone head needs at least one embedding frame" }
        val environment = OrtEnvironment.getEnvironment()
        val shape = longArrayOf(frames.frameCount.toLong(), frames.dimension.toLong())
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(frames.rowMajorValues), shape).use { inputTensor ->
            model.session.run(mapOf(MODEL_INPUT_NAME to inputTensor), setOf(MODEL_OUTPUT_NAME)).use { outputs ->
                val probabilities = outputs.get(MODEL_OUTPUT_NAME).get() as OnnxTensor
                val labelCount = probabilities.info.shape[1].toInt()
                check(labelCount == model.labels.labels.size) { "drone head returned $labelCount columns for ${model.labels.labels.size} labels" }
                FloatArray(frames.frameCount * labelCount).also { probabilities.floatBuffer.get(it) }
            }
        }
    }

    override fun release() = lifecycle.release()

    companion object {
        /** Model I/O names (server `DroneHeadClassifier` contract, not tunables). */
        const val MODEL_INPUT_NAME = "embedding"
        const val MODEL_OUTPUT_NAME = "Identity:0"

        val modelFileNames = listOf(FieldModelCatalog.DRONE_HEAD_MODEL_FILE_NAME, FieldModelCatalog.DRONE_HEAD_METADATA_FILE_NAME)

        fun fromModelStore(store: FieldModelStore, configuration: FieldClassifierConfiguration) =
            DroneHeadOnnxClassifier(FieldChainMemberModelFiles.fromModelStore(store, FieldModelMemberIds.DRONE_HEAD, modelFileNames), configuration)
    }
}

private const val METADATA_LABELS_KEY = "labels"
private const val METADATA_NEGATIVE_LABEL_KEY = "negative_label"

/**
 * `labels` and `negative_label` from the head's metadata sidecar. A missing
 * `negative_label` stays null: Rust's label-set resolution then applies the
 * server's rule (legacy binary heads), so no Kotlin guess is made here.
 */
internal fun readEmbeddingHeadLabels(metadataFile: File): FieldEmbeddingHeadLabels {
    val metadata = org.json.JSONObject(metadataFile.readText())
    val labelArray = metadata.getJSONArray(METADATA_LABELS_KEY)
    val labels = List(labelArray.length()) { labelArray.getString(it) }
    require(labels.isNotEmpty()) { "embedding head metadata lists no labels" }
    val negativeLabel = if (metadata.isNull(METADATA_NEGATIVE_LABEL_KEY)) null else metadata.getString(METADATA_NEGATIVE_LABEL_KEY)
    return FieldEmbeddingHeadLabels(labels, negativeLabel)
}

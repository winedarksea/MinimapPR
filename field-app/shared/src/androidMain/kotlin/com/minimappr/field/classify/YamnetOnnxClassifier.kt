package com.minimappr.field.classify

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.FieldModelStore
import java.nio.FloatBuffer

/**
 * YAMNet ONNX export (`scripts/export_yamnet_onnx.py`, phase M2) on ONNX
 * Runtime CPU. Contract: input `waveform` float32 `[samples]`, 16 kHz mono,
 * conditioned before the model (Rust: windowed-sinc resample, then the
 * server's `yamnet` bounded-RMS-gain profile); outputs `scores [N,521]`
 * (sigmoid) and `embeddings [N,1024]`, one row per 0.96 s patch at a 0.48 s
 * hop. The clip score is the patch mean, as the server's YAMNetClassifier
 * computes it. `log_mel_spectrogram` is not requested.
 */
class YamnetOnnxClassifier(
    modelFiles: FieldChainMemberModelFiles,
    private val configuration: FieldClassifierConfiguration,
    private val chainConfiguration: FieldClassifierChainConfiguration,
) : FieldSoundEventClassifier {
    private class LoadedModel(val session: OrtSession, val classMap: YamnetClassMap)

    private val lifecycle = OnnxChainMemberModelLifecycle(
        modelFiles,
        load = { files ->
            val classMap = files.getValue(FieldModelCatalog.YAMNET_CLASS_MAP_FILE_NAME).bufferedReader().useLines { YamnetClassMap.parse(it) }
            LoadedModel(createOnnxSessionFromFile(files.getValue(FieldModelCatalog.YAMNET_MODEL_FILE_NAME), configuration.intraOpThreadCount), classMap)
        },
        close = { it.session.close() },
    )

    override val inputSampleRateHz: Int get() = chainConfiguration.yamnetInputSampleRateHz
    override val windowSampleCount: Int get() = chainConfiguration.yamnetWindowSampleCount
    override val classMap: YamnetClassMap? get() = lifecycle.loadedModel?.classMap

    override fun currentAvailability(): FieldClassifierAvailability = lifecycle.currentAvailability()

    override fun ensureLoaded(): FieldClassifierAvailability = lifecycle.ensureLoaded()

    override fun classifyWindow(samples: FloatArray): FieldSoundEventWindowOutput {
        val model = lifecycle.requireLoaded()
        // The 32 kHz BirdNET window is twice as long: a wrong-model fetch fails here, never mis-scores.
        require(samples.size == windowSampleCount) { "YAMNet window has ${samples.size} samples, expected $windowSampleCount" }
        val environment = OrtEnvironment.getEnvironment()
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(samples), longArrayOf(samples.size.toLong())).use { inputTensor ->
            model.session.run(mapOf(MODEL_INPUT_NAME to inputTensor), setOf(MODEL_SCORES_OUTPUT_NAME, MODEL_EMBEDDINGS_OUTPUT_NAME)).use { outputs ->
                val scores = outputs.get(MODEL_SCORES_OUTPUT_NAME).get() as OnnxTensor
                val embeddings = outputs.get(MODEL_EMBEDDINGS_OUTPUT_NAME).get() as OnnxTensor
                FieldSoundEventWindowOutput(
                    meanClassScores = patchMean(scores),
                    embeddingFrames = embeddings.toFrames(),
                )
            }
        }
    }

    override fun release() = lifecycle.release()

    private fun patchMean(scores: OnnxTensor): FloatArray {
        val (patchCount, classCount) = scores.info.shape.let { it[0].toInt() to it[1].toInt() }
        check(patchCount > 0) { "YAMNet returned no patches" }
        val values = FloatArray(patchCount * classCount).also { scores.floatBuffer.get(it) }
        return FloatArray(classCount) { column ->
            var sum = 0.0
            for (patch in 0 until patchCount) sum += values[patch * classCount + column]
            (sum / patchCount).toFloat()
        }
    }

    private fun OnnxTensor.toFrames(): FieldEmbeddingFrames {
        val (frameCount, dimension) = info.shape.let { it[0].toInt() to it[1].toInt() }
        return FieldEmbeddingFrames(FloatArray(frameCount * dimension).also { floatBuffer.get(it) }, frameCount, dimension)
    }

    companion object {
        /** Model I/O names (M2 export contract, not tunables). */
        const val MODEL_INPUT_NAME = "waveform"
        const val MODEL_SCORES_OUTPUT_NAME = "scores"
        const val MODEL_EMBEDDINGS_OUTPUT_NAME = "embeddings"

        val modelFileNames = listOf(FieldModelCatalog.YAMNET_MODEL_FILE_NAME, FieldModelCatalog.YAMNET_CLASS_MAP_FILE_NAME)

        fun fromModelStore(store: FieldModelStore, configuration: FieldClassifierConfiguration, chainConfiguration: FieldClassifierChainConfiguration) =
            YamnetOnnxClassifier(FieldChainMemberModelFiles.fromModelStore(store, FieldModelMemberIds.YAMNET, modelFileNames), configuration, chainConfiguration)
    }
}

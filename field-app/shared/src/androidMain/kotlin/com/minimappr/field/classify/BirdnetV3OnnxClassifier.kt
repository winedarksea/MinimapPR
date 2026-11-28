package com.minimappr.field.classify

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.FieldModelStore
import java.io.File
import java.nio.FloatBuffer

/**
 * BirdNET+ V3.0 FP16-pruned ONNX on ONNX Runtime (CPU execution provider).
 *
 * I/O contract copied from the PWA (`minimappr-frontend/field/field-birdnet-interop.js`)
 * and `docs/field_mode_progress/birdnet_v3.md`: input `input` float32
 * `[1, samples]` of raw 32 kHz PCM (no normalisation; the spectrogram is
 * in-graph and the model is level invariant); output `predictions`
 * `[1, 11725]` already sigmoid-activated (probabilities, not logits). The
 * `embeddings` output is not requested, so ORT skips copying it out.
 *
 * Loads from the file path (not a byte array) so the 72 MB model never sits
 * on the Java heap; the A03s has little RAM. Not thread-safe by design: only
 * `FieldClassificationWorker`'s thread calls it.
 */
class BirdnetV3OnnxClassifier(
    modelFiles: FieldChainMemberModelFiles,
    private val modelFileName: String,
    private val labelsFileName: String,
    private val configuration: FieldClassifierConfiguration,
) : FieldSpeciesClassifier {
    /** Fixed files (the pushed directory or a test path); missing files read as ModelMissing. */
    constructor(modelFile: File, labelsFile: File, configuration: FieldClassifierConfiguration) : this(
        fixedFiles(modelFile, labelsFile),
        modelFile.name,
        labelsFile.name,
        configuration,
    )

    private class LoadedModel(val session: OrtSession, val labels: BirdnetV3LabelTable)

    private val lifecycle = OnnxChainMemberModelLifecycle(
        modelFiles,
        load = { files ->
            val labels = files.getValue(labelsFileName).bufferedReader().useLines { BirdnetV3LabelTable.parse(it) }
            LoadedModel(createOnnxSessionFromFile(files.getValue(modelFileName), configuration.intraOpThreadCount), labels)
        },
        close = { it.session.close() },
    )

    override val inputSampleRateHz: Int get() = configuration.inputSampleRateHz
    override val windowSampleCount: Int get() = configuration.windowSampleCount

    override fun currentAvailability(): FieldClassifierAvailability = lifecycle.currentAvailability()

    override fun ensureLoaded(): FieldClassifierAvailability = lifecycle.ensureLoaded()

    override fun classifyWindow(samples: FloatArray, rankedSpeciesCount: Int): List<ScoredSpecies> {
        val model = lifecycle.requireLoaded()
        require(samples.size == windowSampleCount) { "window has ${samples.size} samples, expected $windowSampleCount" }
        val environment = OrtEnvironment.getEnvironment()
        val inputShape = longArrayOf(SINGLE_WINDOW_BATCH_SIZE, samples.size.toLong())
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(samples), inputShape).use { inputTensor ->
            model.session.run(mapOf(MODEL_INPUT_NAME to inputTensor), setOf(MODEL_PREDICTIONS_OUTPUT_NAME)).use { outputs ->
                val predictions = outputs.get(MODEL_PREDICTIONS_OUTPUT_NAME).get() as OnnxTensor
                val buffer = predictions.floatBuffer
                val scores = FloatArray(buffer.remaining()).also { buffer.get(it) }
                model.labels.scoredSpecies(scores, rankedSpeciesCount)
            }
        }
    }

    /** Frees the native session; a later [ensureLoaded] reloads. Also clears a sticky load failure. */
    override fun release() = lifecycle.release()

    companion object {
        /** Model I/O names (V3 contract, not tunables). */
        const val MODEL_INPUT_NAME = "input"
        const val MODEL_PREDICTIONS_OUTPUT_NAME = "predictions"
        private const val SINGLE_WINDOW_BATCH_SIZE = 1L

        private fun fixedFiles(modelFile: File, labelsFile: File): FieldChainMemberModelFiles {
            val filesByName = listOf(modelFile, labelsFile).associateBy { it.name }
            return FieldChainMemberModelFiles(FieldModelMemberIds.BIRDNET, filesByName.keys.toList()) { _, fileName ->
                filesByName.getValue(fileName).takeIf { it.isFile && it.length() > 0 }?.absolutePath
            }
        }

        /** Model directory the push script writes: `/sdcard/Android/data/<app>/files/<modelDirectoryName>/`. */
        fun modelDirectory(context: Context, configuration: FieldClassifierConfiguration): File =
            checkNotNull(context.getExternalFilesDir(configuration.modelDirectoryName)) { "external files dir unavailable" }

        /** Pushed files only (scripts and the on-device test); sessions resolve through [fromModelStore]. */
        fun forApplicationModelDirectory(context: Context, configuration: FieldClassifierConfiguration): BirdnetV3OnnxClassifier {
            val directory = modelDirectory(context, configuration)
            return BirdnetV3OnnxClassifier(File(directory, configuration.modelFileName), File(directory, configuration.labelsFileName), configuration)
        }

        /** Files from K1's model store (bundled → downloaded → pushed, hash-checked). */
        fun fromModelStore(store: FieldModelStore, configuration: FieldClassifierConfiguration): BirdnetV3OnnxClassifier {
            val fileNames = listOf(FieldModelCatalog.BIRDNET_MODEL_FILE_NAME, FieldModelCatalog.BIRDNET_LABELS_FILE_NAME)
            return BirdnetV3OnnxClassifier(
                FieldChainMemberModelFiles.fromModelStore(store, FieldModelMemberIds.BIRDNET, fileNames),
                FieldModelCatalog.BIRDNET_MODEL_FILE_NAME,
                FieldModelCatalog.BIRDNET_LABELS_FILE_NAME,
                configuration,
            )
        }
    }
}

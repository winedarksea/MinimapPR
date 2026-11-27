package com.minimappr.field.classify

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import com.minimappr.field.FieldClassifierConfiguration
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
    private val modelFile: File,
    private val labelsFile: File,
    private val configuration: FieldClassifierConfiguration,
) : FieldSpeciesClassifier {
    private class LoadedModel(val session: OrtSession, val labels: BirdnetV3LabelTable)

    private var loadedModel: LoadedModel? = null
    private var loadFailure: FieldClassifierAvailability.LoadFailed? = null
    private var lastModelLoadMilliseconds = 0L

    override val inputSampleRateHz: Int get() = configuration.inputSampleRateHz
    override val windowSampleCount: Int get() = configuration.windowSampleCount

    override fun currentAvailability(): FieldClassifierAvailability {
        if (loadedModel != null) return FieldClassifierAvailability.Ready(lastModelLoadMilliseconds)
        loadFailure?.let { return it }
        val missing = listOf(modelFile, labelsFile).filterNot { it.isFile && it.length() > 0 }
        if (missing.isNotEmpty()) return FieldClassifierAvailability.ModelMissing(missing.map { it.absolutePath })
        return FieldClassifierAvailability.ModelPresentNotLoaded
    }

    override fun ensureLoaded(): FieldClassifierAvailability {
        val availability = currentAvailability()
        if (availability != FieldClassifierAvailability.ModelPresentNotLoaded) return availability
        val loadStarted = SystemClock.elapsedRealtime()
        return try {
            val labels = labelsFile.bufferedReader().useLines { BirdnetV3LabelTable.parse(it) }
            val session = createSession()
            loadedModel = LoadedModel(session, labels)
            lastModelLoadMilliseconds = SystemClock.elapsedRealtime() - loadStarted
            FieldClassifierAvailability.Ready(lastModelLoadMilliseconds)
        } catch (failure: OrtException) {
            recordLoadFailure(failure)
        } catch (failure: IllegalArgumentException) {
            recordLoadFailure(failure)
        } catch (failure: java.io.IOException) {
            recordLoadFailure(failure)
        } catch (failure: OutOfMemoryError) {
            // A 2-3 GB phone can genuinely fail here; report it, keep Stage 1 running.
            recordLoadFailure(failure)
        }
    }

    private fun createSession(): OrtSession {
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(configuration.intraOpThreadCount)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        return options.use { OrtEnvironment.getEnvironment().createSession(modelFile.absolutePath, it) }
    }

    private fun recordLoadFailure(failure: Throwable): FieldClassifierAvailability.LoadFailed =
        FieldClassifierAvailability.LoadFailed(failure.toString()).also { loadFailure = it }

    override fun classifyWindow(samples: FloatArray, rankedSpeciesCount: Int): List<ScoredSpecies> {
        val model = checkNotNull(loadedModel) { "classifyWindow before a successful ensureLoaded" }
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
    override fun release() {
        loadedModel?.session?.close()
        loadedModel = null
        loadFailure = null
    }

    companion object {
        /** Model I/O names (V3 contract, not tunables). */
        const val MODEL_INPUT_NAME = "input"
        const val MODEL_PREDICTIONS_OUTPUT_NAME = "predictions"
        private const val SINGLE_WINDOW_BATCH_SIZE = 1L

        /** Model directory the push script writes: `/sdcard/Android/data/<app>/files/<modelDirectoryName>/`. */
        fun modelDirectory(context: Context, configuration: FieldClassifierConfiguration): File =
            checkNotNull(context.getExternalFilesDir(configuration.modelDirectoryName)) { "external files dir unavailable" }

        fun forApplicationModelDirectory(context: Context, configuration: FieldClassifierConfiguration): BirdnetV3OnnxClassifier {
            val directory = modelDirectory(context, configuration)
            return BirdnetV3OnnxClassifier(File(directory, configuration.modelFileName), File(directory, configuration.labelsFileName), configuration)
        }
    }
}

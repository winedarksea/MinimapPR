package com.minimappr.field.classify

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import android.util.Log
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.FieldModelStore
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import kotlin.coroutines.cancellation.CancellationException

/**
 * BirdNET+ Geomodel V3.0.5 FP16 ONNX: input `input` float32 `[1, 3]` =
 * `[latitude°, longitude°, week 1..48]`, output `probabilities`
 * `[1, 14057]` (sigmoid in-graph). Read from the graph in Phase 0; see
 * docs/field_mode_progress/birdnet_v3.md "Geomodel V3.0.5". Runs a few
 * times per run (week change or a move of kilometres), so one thread.
 */
class BirdnetGeomodelOnnxEvaluator private constructor(
    private val session: OrtSession,
    private val labelJoin: BirdnetGeomodelLabelJoin,
) : FieldGeomodelOccurrenceSource, Closeable {
    private var closed = false

    /** Synchronized with [close]: a run stopping mid-evaluation waits rather than freeing the session under it. */
    @Synchronized
    override fun occurrencesByAudioRow(latitudeDegrees: Double, longitudeDegrees: Double, week: Int): FloatArray {
        // Only reachable from the run's cancelled regional coroutine.
        if (closed) throw CancellationException("geomodel closed with its run")
        val input = floatArrayOf(latitudeDegrees.toFloat(), longitudeDegrees.toFloat(), week.toFloat())
        val environment = OrtEnvironment.getEnvironment()
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(input), INPUT_SHAPE).use { tensor ->
            session.run(mapOf(MODEL_INPUT_NAME to tensor), setOf(MODEL_OUTPUT_NAME)).use { outputs ->
                val buffer = (outputs.get(MODEL_OUTPUT_NAME).get() as OnnxTensor).floatBuffer
                labelJoin.occurrencesByAudioRow(FloatArray(buffer.remaining()).also { buffer.get(it) })
            }
        }
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        session.close()
    }

    companion object {
        private const val LOG_TAG = "BirdnetGeomodel"
        const val MODEL_INPUT_NAME = "input"
        const val MODEL_OUTPUT_NAME = "probabilities"
        private val INPUT_SHAPE = longArrayOf(1, 3)
        private const val INTRA_OP_THREAD_COUNT = 1

        /**
         * Null (logged) when the bundled model or its labels are not Ready or
         * fail to load: the regional check then reports NO_MODEL and flags
         * nothing. Reads and hashes files: call off the main thread.
         */
        fun loadOrNull(modelStore: FieldModelStore, audioLabels: BirdnetV3LabelTable): BirdnetGeomodelOnnxEvaluator? {
            fun readyFile(fileName: String): File? =
                modelStore.resolvedFile(FieldModelMemberIds.BIRDNET_GEOMODEL, fileName)?.let { File(it.absolutePath) }
            val modelFile = readyFile(FieldModelCatalog.BIRDNET_GEOMODEL_MODEL_FILE_NAME) ?: return null
            val labelsFile = readyFile(FieldModelCatalog.BIRDNET_GEOMODEL_LABELS_FILE_NAME) ?: return null
            return try {
                val join = labelsFile.bufferedReader().useLines { BirdnetGeomodelLabelJoin.build(it, audioLabels) }
                Log.i(LOG_TAG, "geomodel joined ${join.joinedAudioRowCount}/${join.audioRowCount} audio labels")
                BirdnetGeomodelOnnxEvaluator(createOnnxSessionFromFile(modelFile, INTRA_OP_THREAD_COUNT), join)
            } catch (failure: IOException) {
                Log.w(LOG_TAG, "geomodel unreadable: $failure")
                null
            } catch (failure: IllegalArgumentException) {
                Log.w(LOG_TAG, "geomodel labels malformed: $failure")
                null
            } catch (failure: OrtException) {
                Log.w(LOG_TAG, "geomodel failed to load: $failure")
                null
            }
        }
    }
}

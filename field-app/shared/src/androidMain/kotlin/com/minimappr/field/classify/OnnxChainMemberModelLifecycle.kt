package com.minimappr.field.classify

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import android.os.SystemClock
import java.io.File

/**
 * Lazy load / sticky failure / release for one chain member's ONNX model(s),
 * shared by BirdNET, YAMNet and the drone head. Files come from
 * [FieldChainMemberModelFiles] on every availability check, so a model that
 * becomes Ready mid-run is picked up; a missing file reports
 * [FieldClassifierAvailability.ModelMissing] naming `<member>/<file>`.
 * Not thread-safe by design: only the classifier worker thread calls it.
 */
internal class OnnxChainMemberModelLifecycle<LoadedModel : Any>(
    private val modelFiles: FieldChainMemberModelFiles,
    /** Builds the loaded model from file name → file; may throw any of the load failures caught below. */
    private val load: (Map<String, File>) -> LoadedModel,
    private val close: (LoadedModel) -> Unit,
) : FieldClassifierModelLifecycle {
    private var loadFailure: FieldClassifierAvailability.LoadFailed? = null
    private var lastModelLoadMilliseconds = 0L

    var loadedModel: LoadedModel? = null
        private set

    override fun currentAvailability(): FieldClassifierAvailability {
        if (loadedModel != null) return FieldClassifierAvailability.Ready(lastModelLoadMilliseconds)
        loadFailure?.let { return it }
        val missing = modelFiles.missingFileDescriptions()
        if (missing.isNotEmpty()) return FieldClassifierAvailability.ModelMissing(missing)
        return FieldClassifierAvailability.ModelPresentNotLoaded
    }

    override fun ensureLoaded(): FieldClassifierAvailability {
        val availability = currentAvailability()
        if (availability != FieldClassifierAvailability.ModelPresentNotLoaded) return availability
        val paths = modelFiles.resolvedAbsolutePaths() ?: return currentAvailability()
        val loadStarted = SystemClock.elapsedRealtime()
        return try {
            loadedModel = load(paths.mapValues { File(it.value) })
            lastModelLoadMilliseconds = SystemClock.elapsedRealtime() - loadStarted
            FieldClassifierAvailability.Ready(lastModelLoadMilliseconds)
        } catch (failure: OrtException) {
            recordLoadFailure(failure)
        } catch (failure: IllegalArgumentException) {
            recordLoadFailure(failure)
        } catch (failure: java.io.IOException) {
            recordLoadFailure(failure)
        } catch (failure: org.json.JSONException) {
            recordLoadFailure(failure)
        } catch (failure: OutOfMemoryError) {
            // A 2-3 GB phone can genuinely fail here; report it, keep Stage 1 running.
            recordLoadFailure(failure)
        }
    }

    private fun recordLoadFailure(failure: Throwable): FieldClassifierAvailability.LoadFailed =
        FieldClassifierAvailability.LoadFailed(failure.toString()).also { loadFailure = it }

    /** Frees the native session(s); a later [ensureLoaded] reloads. Also clears a sticky load failure. */
    override fun release() {
        loadedModel?.let(close)
        loadedModel = null
        loadFailure = null
    }

    fun requireLoaded(): LoadedModel = checkNotNull(loadedModel) { "inference before a successful ensureLoaded" }
}

/** CPU-EP session from a file path (never a byte array: large models stay off the Java heap). */
internal fun createOnnxSessionFromFile(modelFile: File, intraOpThreadCount: Int): OrtSession {
    val options = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(intraOpThreadCount)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }
    return options.use { OrtEnvironment.getEnvironment().createSession(modelFile.absolutePath, it) }
}

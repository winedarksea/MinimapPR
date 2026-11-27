package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.capture.DropWhileBusyBackpressureGate
import com.minimappr.field.recording.DiscardingFieldRunEventLog
import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.LinkedBlockingQueue

private const val NANOSECONDS_PER_MILLISECOND = 1_000_000.0
private const val WORKER_THREAD_NAME = "field-classifier"

/**
 * Runs the species classifier on one dedicated thread.
 *
 * [offerWindow] never blocks: while a window is in flight, newer windows are
 * dropped and counted ([DropWhileBusyBackpressureGate]) rather than queued, so
 * a slow phone falls behind by skipping windows, never by stalling capture or
 * the device tick. The window's PCM is fetched on the worker thread too, so
 * the capture thread never copies, resamples or decodes it. The worker
 * thread owns the classifier's lifecycle: it loads lazily on the first
 * accepted window and releases on exit (also when the loop dies), so stop
 * never frees a model under a running inference. A throw from the PCM
 * provider or from [onWindowClassified] is counted and logged; it never ends
 * the thread or leaves the gate held.
 *
 * One worker per run: [start] once, [stop] once.
 */
class FieldClassificationWorker(
    private val classifier: FieldSpeciesClassifier,
    private val configuration: FieldClassifierConfiguration,
    private val eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
    /** Called on the worker thread for every classified window (including ones with no reported species). Throws are counted, not fatal. */
    private val onWindowClassified: (FieldWindowClassificationReport) -> Unit = {},
    private val monotonicNanoTime: () -> Long = System::nanoTime,
) {
    private class PendingWindow(val windowKey: FieldClassificationWindowKey, val samplesProvider: () -> FloatArray, val offeredAtNanoTime: Long)

    private val backpressureGate = DropWhileBusyBackpressureGate()
    // Unbounded only in type: the gate admits one window at a time; the
    // extra slot is the stop sentinel.
    private val handoffQueue = LinkedBlockingQueue<PendingWindow>()
    private val stopSentinel = PendingWindow(FieldClassificationWindowKey(-1, 0), { FloatArray(0) }, 0)
    private val mutableStatus = MutableStateFlow(FieldClassifierStatus(availability = classifier.currentAvailability()))
    private var totalInferenceMilliseconds = 0.0

    @Volatile
    private var acceptingWindows = false
    private var workerThread: Thread? = null

    val status: StateFlow<FieldClassifierStatus> = mutableStatus.asStateFlow()

    fun start() {
        check(workerThread == null) { "worker already started" }
        logAvailability(mutableStatus.value.availability)
        acceptingWindows = true
        workerThread = Thread(::runWorkerLoop, WORKER_THREAD_NAME).apply {
            isDaemon = true
            start()
        }
    }

    /**
     * Hands a window to the classifier unless one is already in flight.
     * [samplesProvider] runs later on the worker thread, only for an accepted
     * window and only once the model is ready, so neither a dropped window
     * nor the caller's thread pays for the PCM. It must still find the window
     * buffered then (the rolling buffer outlasts one inference by far); if it
     * throws, the window is counted in `pcmUnavailableWindowCount`.
     * Returns true if accepted.
     */
    fun offerWindow(windowKey: FieldClassificationWindowKey, samplesProvider: () -> FloatArray): Boolean {
        if (!acceptingWindows) return false
        if (!backpressureGate.tryAcquire()) {
            val dropped = backpressureGate.droppedWindowCount
            mutableStatus.update { it.copy(droppedBusyWindowCount = dropped) }
            eventLog.append(FieldRunEventTypes.CLASSIFICATION_DROP) {
                put("first_device_sample_index", windowKey.firstDeviceSampleIndex)
                put("dropped_busy_total", dropped)
            }
            return false
        }
        mutableStatus.update { it.copy(acceptedWindowCount = backpressureGate.acceptedWindowCount, windowInFlight = true) }
        handoffQueue.put(PendingWindow(windowKey, samplesProvider, monotonicNanoTime()))
        return true
    }

    /** Stops accepting windows, waits (bounded) for the in-flight one; the model is released by the worker thread. */
    fun stop() {
        val thread = workerThread ?: return
        acceptingWindows = false
        handoffQueue.put(stopSentinel)
        thread.join(configuration.workerStopJoinTimeoutMilliseconds)
    }

    private fun runWorkerLoop() {
        try {
            while (true) {
                val pending = handoffQueue.take()
                if (pending === stopSentinel) break
                try {
                    processWindow(pending)
                } catch (unexpected: Exception) {
                    // Last line of defence: one bad window must not end the worker.
                    recordWindowFailure(pending, "failed", unexpected) { it.copy(failedWindowCount = it.failedWindowCount + 1) }
                } finally {
                    mutableStatus.update { it.copy(windowInFlight = false) }
                    backpressureGate.release()
                }
            }
        } finally {
            acceptingWindows = false
            classifier.release()
            publishAvailability(classifier.currentAvailability())
        }
    }

    private fun recordWindowFailure(
        pending: PendingWindow,
        outcome: String,
        failure: Throwable,
        countFailure: (FieldClassifierStatus) -> FieldClassifierStatus,
    ) {
        mutableStatus.update(countFailure)
        eventLog.append(FieldRunEventTypes.CLASSIFICATION_WINDOW) {
            put("first_device_sample_index", pending.windowKey.firstDeviceSampleIndex)
            put("outcome", outcome)
            put("error", failure.toString())
        }
    }

    private fun processWindow(pending: PendingWindow) {
        val availability = when (val current = classifier.currentAvailability()) {
            // A failed load is not retried per window: reloading 70 MB every
            // 3 s would only repeat the failure and thrash memory.
            is FieldClassifierAvailability.LoadFailed, is FieldClassifierAvailability.Ready -> current
            // Missing is re-checked each window so a model pushed mid-run is picked up.
            else -> classifier.ensureLoaded()
        }
        publishAvailability(availability)
        if (availability !is FieldClassifierAvailability.Ready) {
            mutableStatus.update { it.copy(skippedUnavailableWindowCount = it.skippedUnavailableWindowCount + 1) }
            eventLog.append(FieldRunEventTypes.CLASSIFICATION_WINDOW) {
                put("first_device_sample_index", pending.windowKey.firstDeviceSampleIndex)
                put("outcome", "skipped_${availability.wireName}")
                put("dropped_busy_total", backpressureGate.droppedWindowCount)
            }
            return
        }
        val samples = try {
            pending.samplesProvider()
        } catch (providerFailure: Exception) {
            recordWindowFailure(pending, "pcm_unavailable", providerFailure) { it.copy(pcmUnavailableWindowCount = it.pcmUnavailableWindowCount + 1) }
            return
        }
        val inferenceStartNanoTime = monotonicNanoTime()
        val rankedSpecies = try {
            classifier.classifyWindow(samples, configuration.rankedSpeciesCount)
        } catch (inferenceFailure: Exception) {
            recordWindowFailure(pending, "failed", inferenceFailure) { it.copy(failedWindowCount = it.failedWindowCount + 1) }
            return
        }
        val inferenceEndNanoTime = monotonicNanoTime()
        val report = FieldWindowClassificationReport(
            windowKey = pending.windowKey,
            rankedSpecies = rankedSpecies,
            reportedSpecies = rankedSpecies.filter { it.score >= configuration.reportScoreThreshold },
            inferenceMilliseconds = (inferenceEndNanoTime - inferenceStartNanoTime) / NANOSECONDS_PER_MILLISECOND,
            queueWaitMilliseconds = (inferenceStartNanoTime - pending.offeredAtNanoTime) / NANOSECONDS_PER_MILLISECOND,
        )
        recordClassified(report)
        try {
            onWindowClassified(report)
        } catch (callbackFailure: Exception) {
            // e.g. report_classification refusing, or a destroyed FFI object racing close.
            recordWindowFailure(pending, "report_failed", callbackFailure) { it.copy(reportFailedWindowCount = it.reportFailedWindowCount + 1) }
        }
    }

    private fun recordClassified(report: FieldWindowClassificationReport) {
        totalInferenceMilliseconds += report.inferenceMilliseconds
        mutableStatus.update { previous ->
            val classifiedCount = previous.classifiedWindowCount + 1
            previous.copy(
                classifiedWindowCount = classifiedCount,
                lastInferenceMilliseconds = report.inferenceMilliseconds,
                maximumInferenceMilliseconds = maxOf(previous.maximumInferenceMilliseconds ?: 0.0, report.inferenceMilliseconds),
                meanInferenceMilliseconds = totalInferenceMilliseconds / classifiedCount,
                lastReport = report,
            )
        }
        val top = report.rankedSpecies.firstOrNull()
        eventLog.append(FieldRunEventTypes.CLASSIFICATION_WINDOW) {
            put("first_device_sample_index", report.windowKey.firstDeviceSampleIndex)
            put("device_sample_count", report.windowKey.deviceSampleCount)
            put("outcome", "classified")
            put("inference_ms", report.inferenceMilliseconds)
            put("queue_wait_ms", report.queueWaitMilliseconds)
            put("top_label_id", top?.labelId)
            put("top_common_name", top?.commonName)
            put("top_score", top?.score)
            put("reported_count", report.reportedSpecies.size)
            put("dropped_busy_total", backpressureGate.droppedWindowCount)
        }
    }

    private fun publishAvailability(availability: FieldClassifierAvailability) {
        val previous = mutableStatus.value.availability
        if (availability == previous) return
        mutableStatus.update { it.copy(availability = availability) }
        logAvailability(availability)
    }

    private fun logAvailability(availability: FieldClassifierAvailability) {
        eventLog.append(FieldRunEventTypes.CLASSIFIER_STATE) {
            put("state", availability.wireName)
            when (availability) {
                is FieldClassifierAvailability.Ready -> put("model_load_ms", availability.modelLoadMilliseconds)
                is FieldClassifierAvailability.ModelMissing -> putStrings("missing_files", availability.missingFilePaths)
                is FieldClassifierAvailability.LoadFailed -> put("reason", availability.reason)
                FieldClassifierAvailability.ModelPresentNotLoaded -> Unit
            }
        }
    }
}

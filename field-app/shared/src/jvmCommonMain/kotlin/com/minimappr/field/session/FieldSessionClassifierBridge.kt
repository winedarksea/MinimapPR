package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.classify.FieldClassificationWindowKey
import com.minimappr.field.classify.FieldClassificationWorker
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.classify.FieldSpeciesClassifier
import com.minimappr.field.classify.FieldWindowClassificationReport
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldClassificationWindow
import com.minimappr.field.recording.DiscardingFieldRunEventLog
import com.minimappr.field.recording.FieldRunEventLog
import kotlinx.coroutines.flow.StateFlow

/**
 * Connects [FieldSessionController]'s on-duty windows to the one-thread
 * [FieldClassificationWorker] and its detections back to
 * `report_classification`. Shared by the Android runner (real BirdNET) and
 * the JVM loopback test (fake classifier), so both exercise one path.
 *
 * [reportDetections] runs on the classifier thread with the window as the
 * device announced it and the above-threshold species; windows with no
 * reported species are not passed on (the FFI never filters by score).
 */
class FieldSessionClassifierBridge(
    classifier: FieldSpeciesClassifier,
    configuration: FieldClassifierConfiguration,
    eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
    private val reportDetections: (FieldClassificationWindow, List<ScoredSpecies>) -> Unit,
) : FieldClassificationWindowSink {
    // The worker admits one window at a time, so one slot recovers the full
    // FFI window (contrast, band) for the report. Written inside the PCM
    // provider, which runs on the worker thread just before classification.
    @Volatile
    private var windowInFlight: FieldClassificationWindow? = null

    private val worker = FieldClassificationWorker(classifier, configuration, eventLog, onWindowClassified = ::onWindowClassified)

    val status: StateFlow<FieldClassifierStatus> get() = worker.status

    fun start() = worker.start()

    fun stop() = worker.stop()

    override fun offerClassificationWindow(window: FieldClassificationWindow, pcmProvider: () -> FloatArray) {
        val key = FieldClassificationWindowKey(window.firstDeviceSampleIndex.toLong(), window.sampleCount.toLong())
        worker.offerWindow(key) {
            windowInFlight = window
            pcmProvider()
        }
    }

    private fun onWindowClassified(report: FieldWindowClassificationReport) {
        val window = windowInFlight?.takeIf { it.firstDeviceSampleIndex.toLong() == report.windowKey.firstDeviceSampleIndex } ?: return
        windowInFlight = null
        if (report.reportedSpecies.isNotEmpty()) reportDetections(window, report.reportedSpecies)
    }
}

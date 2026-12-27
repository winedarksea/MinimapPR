package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.classify.FieldClassificationWindowKey
import com.minimappr.field.classify.FieldClassificationWindowPcmProvider
import com.minimappr.field.classify.FieldClassificationWorker
import com.minimappr.field.classify.FieldClassifierChainConfiguration
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierChainPlanSource
import com.minimappr.field.classify.FieldClassifierChainStage
import com.minimappr.field.classify.FieldClassifierChainStageFactory
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.classify.FieldSpeciesClassifier
import com.minimappr.field.classify.FieldSpeciesRowAdmission
import com.minimappr.field.classify.FieldWindowClassificationReport
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldClassificationWindow
import com.minimappr.field.recording.DiscardingFieldRunEventLog
import com.minimappr.field.recording.FieldRunEventLog
import kotlinx.coroutines.flow.StateFlow

/**
 * Connects [FieldSessionController]'s on-duty windows to the one-thread
 * [FieldClassificationWorker] (the classifier chain) and its detections back
 * to `report_classification`. Shared by the Android runner (real models) and
 * the JVM loopback tests (fakes), so both exercise one path.
 *
 * [reportDetections] runs on the classifier thread once per member that
 * detected something in a window (once more for species uncertain here), with the window as the device announced
 * it and that member's detections. All species in one call share one
 * [ScoredSpecies.classifierModelId] (their label ids are in its label
 * space), which is the `classifierModelId` `report_classification` needs.
 * Members with no detections are not passed on (the FFI never filters by score).
 */
class FieldSessionClassifierBridge(
    planSource: FieldClassifierChainPlanSource,
    stageFactory: FieldClassifierChainStageFactory,
    configuration: FieldClassifierConfiguration,
    chainConfiguration: FieldClassifierChainConfiguration = FieldClassifierChainConfiguration(),
    eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
    /** The session's regional list for BirdNET (`FieldRegionalPicture.birdnetRowAdmission`). */
    birdnetRowAdmission: () -> FieldSpeciesRowAdmission = { FieldSpeciesRowAdmission.ALL },
    /** A declared model failed to load (`FieldSessionController.reportClassifierModelLoadFailed`). */
    reportClassifierModelLoadFailed: (UShort) -> Unit = {},
    private val reportDetections: (FieldClassificationWindow, List<ScoredSpecies>) -> Unit,
) : FieldClassificationWindowSink {
    /** BirdNET alone, gated at `configuration.reportScoreThreshold` (the pre-chain bridge). */
    constructor(
        classifier: FieldSpeciesClassifier,
        configuration: FieldClassifierConfiguration,
        eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
        reportDetections: (FieldClassificationWindow, List<ScoredSpecies>) -> Unit,
    ) : this(
        FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.birdnetOnly(configuration.reportScoreThreshold.toDouble())),
        { FieldClassifierChainStage.Species(classifier) },
        configuration,
        FieldClassifierChainConfiguration(),
        eventLog,
        reportDetections = reportDetections,
    )

    // The worker admits one window at a time, so one slot recovers the full
    // FFI window (contrast, band) for every member's report of that window.
    // Written inside the PCM provider, which runs on the worker thread just
    // before the first member's inference.
    @Volatile
    private var windowInFlight: FieldClassificationWindow? = null

    private val worker = FieldClassificationWorker(
        planSource, stageFactory, configuration, chainConfiguration, eventLog,
        onWindowClassified = ::onWindowClassified, birdnetRowAdmission = birdnetRowAdmission,
        onClassifierModelLoadFailed = reportClassifierModelLoadFailed,
    )

    val status: StateFlow<FieldClassifierStatus> get() = worker.status

    fun start() = worker.start()

    fun stop() = worker.stop()

    override fun offerClassificationWindow(
        window: FieldClassificationWindow,
        offDutyClassifierModelIds: Set<UShort>,
        pcmProvider: FieldClassificationWindowPcmProvider,
    ) {
        val key = FieldClassificationWindowKey(window.firstDeviceSampleIndex.toLong(), window.sampleCount.toLong())
        worker.offerWindow(key, offDutyClassifierModelIds) { classifierModelId ->
            windowInFlight = window
            pcmProvider.pcmForClassifierModel(classifierModelId)
        }
    }

    /** Per-source rescore for the host (package 10): the worker's own slots, same thread as the chain. */
    override fun offerRescore(request: FieldSourceRescoreRequest, onResult: (FieldSourceRescoreResult) -> Unit) =
        worker.offerRescore(request, onResult)

    private fun onWindowClassified(report: FieldWindowClassificationReport) {
        val window = windowInFlight?.takeIf { it.firstDeviceSampleIndex.toLong() == report.windowKey.firstDeviceSampleIndex } ?: return
        if (report.reportedSpecies.isNotEmpty()) reportDetections(window, report.reportedSpecies)
        // Its own detection: in the same one its higher score would name the likely species' call.
        if (report.uncertainSpecies.isNotEmpty()) reportDetections(window, report.uncertainSpecies)
    }
}

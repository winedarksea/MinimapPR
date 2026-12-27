package com.minimappr.field.session

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.capture.CaptureBlock
import com.minimappr.field.capture.CaptureBlockSink
import com.minimappr.field.capture.float32LittleEndianToFloatArray
import com.minimappr.field.capture.toPcm16LittleEndianBytes
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldClassificationWindow
import com.minimappr.field.ffi.FieldDeviceAction
import com.minimappr.field.ffi.FieldDeviceNotice
import com.minimappr.field.ffi.FieldDeviceSetup
import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldMeshDevice
import com.minimappr.field.ffi.FieldMeshTuning
import com.minimappr.field.ffi.FieldRescoreFailure
import com.minimappr.field.ffi.FieldMotionSample
import com.minimappr.field.ffi.FieldSessionClassifierMember
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.FieldSpeciesScore
import com.minimappr.field.ffi.FieldStage1Event
import com.minimappr.field.ffi.FieldSyncStatus
import com.minimappr.field.location.FieldLocationFix
import com.minimappr.field.playback.ChirpPlaybackPort
import com.minimappr.field.recording.DiscardingFieldRunEventLog
import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.transport.FieldSessionTransport
import com.minimappr.field.transport.FieldSessionTransportListener
import kotlinx.atomicfu.atomic
import kotlinx.atomicfu.locks.SynchronizedObject
import kotlinx.atomicfu.locks.synchronized
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/** Snapshot for the session screen and `SYNC_STATUS` dumpsys line. */
data class FieldSessionStatus(
    val sync: FieldSyncStatus? = null,
    val transport: FieldLanTransportCounters = FieldLanTransportCounters(),
    val transportEndpoint: String? = null,
    val capturedSampleCount: Long = 0,
    val stage1TriggersOpened: Long = 0,
    val stage1OnsetsDetected: Long = 0,
    val emissionsScheduled: Long = 0,
    val emissionsRejected: Long = 0,
    val noticeHistory: List<String> = emptyList(),
    /** Between MIC_ONLY_FOR_THERMAL and THERMAL_RECOVERED: not classifying (history may have rolled past the notice). */
    val micOnlyForThermal: Boolean = false,
    /** The cloud relay refused this session for a lifetime usage cap: it will not reconnect this session. */
    val relaySessionCapReached: Boolean = false,
    val isHost: Boolean = false,
    val failure: String? = null,
    val classification: FieldSessionClassificationCounters = FieldSessionClassificationCounters(),
    /** Latest polled `session_picture()`; null until the first poll. */
    val picture: FieldSessionPicture? = null,
    /** Capture time by call id for the calls in [picture], also where the picture no longer carries it ([FieldCallCaptureTimeMemory]). */
    val callCaptureTimesNs: Map<ULong, Long> = emptyMap(),
    /** Session-wide settings this phone runs (`session_settings()`): the host's on a joiner; null before they arrive. */
    val sessionSettings: FieldSessionSettings? = null,
)

/** Classification seam counters, since the controller started. */
data class FieldSessionClassificationCounters(
    val windowsAnnounced: Long = 0,
    /** Announced while this phone held the rota's classification duty. */
    val windowsOnDuty: Long = 0,
    /** Detections handed to `report_classification` and accepted. */
    val reportsSent: Long = 0,
    /** Refused with NotInSession (joiner before clock lock). */
    val reportsRejectedNotInSession: Long = 0,
)

private const val NOTICE_HISTORY_LENGTH = 8
private const val PEER_RUNS_DIFFERENT_APP_BUILD_TEXT = "Other phone runs a different app build: install the same build on every phone"

/**
 * Owns one [FieldMeshDevice] and wires it to capture (pushed in), a session
 * transport (LAN or relay), a chirp speaker and a ~20 ms tick loop. Platform-neutral: the
 * Android service and the JVM loopback test drive the same class.
 *
 * Time: every device call takes [monotonicNanoTime] (System.nanoTime, the
 * clock family of AudioTimestamp TIMEBASE_MONOTONIC), never wall time.
 *
 * Threading: the Rust device serialises what must be with its own mutex, so
 * capture, transport, tick and classifier threads call it directly and at
 * the same time ([FieldDeviceCallGate]). Action dispatch is
 * thread-safe: transport send enqueues; playback scheduling locks inside
 * the engine; status goes through a StateFlow.
 */
class FieldSessionController(
    deviceSetup: FieldDeviceSetup,
    tuning: FieldMeshTuning,
    private val sessionConfiguration: FieldSessionConfiguration,
    private val transport: FieldSessionTransport?,
    private val playback: ChirpPlaybackPort?,
    private val monotonicNanoTime: () -> Long,
    private val eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
    /** Null: no classifier on this phone (Stage-1 only; windows are counted, not classified). */
    private val classificationSink: FieldClassificationWindowSink? = null,
    /** Host (and solo) only: the enabled chain members it publishes as session settings; joiners pass null. */
    sessionClassifierMembers: List<FieldSessionClassifierMember>? = null,
) : CaptureBlockSink, AutoCloseable {
    val device = FieldMeshDevice(deviceSetup, tuning, monotonicNanoTime(), sessionClassifierMembers)
    private val mutableStatus = MutableStateFlow(FieldSessionStatus(isHost = deviceSetup.role == com.minimappr.field.ffi.FieldDeviceRole.HOST))
    val status: StateFlow<FieldSessionStatus> = mutableStatus.asStateFlow()
    private val emissionsScheduled = atomic(0L)
    private val emissionsRejected = atomic(0L)
    private val stage1TriggersOpened = atomic(0L)
    private val stage1OnsetsDetected = atomic(0L)
    private val classificationWindowsAnnounced = atomic(0L)
    private val classificationWindowsOnDuty = atomic(0L)
    private val classificationReportsSent = atomic(0L)
    private val classificationReportsRejected = atomic(0L)
    private val deviceCallGate = FieldDeviceCallGate(releaseDevice = { device.close() })
    private val newestUnlikelySpeciesRequest = atomic(0)
    /** Only around handing over a finished species list; never while one is made. */
    private val unlikelySpeciesHandoverLock = SynchronizedObject()
    private var lastLoggedRoundId: UInt? = null
    private val jobs = mutableListOf<Job>()

    private val transportListener = object : FieldSessionTransportListener {
        override fun onEnvelopeReceived(envelope: ByteArray) {
            val actions = runCatching { whileOpen { device.receiveEnvelope(monotonicNanoTime(), envelope) } }
                .onFailure { failure -> recordNotice("bad envelope: ${failure.message}") }
                .getOrNull() ?: return
            dispatch(actions)
        }

        override fun onLinkStateChanged(linkUp: Boolean) {
            dispatch(whileOpen { device.setTransportLinkUp(monotonicNanoTime(), linkUp) } ?: return)
        }

        override fun onRelaySessionCapReached() {
            mutableStatus.update { it.copy(relaySessionCapReached = true) }
            dispatch(whileOpen { device.reportRelaySessionCapReached(monotonicNanoTime()) } ?: return)
        }
    }

    fun start(scope: CoroutineScope) {
        transport?.start(transportListener)
        mutableStatus.update { it.copy(transportEndpoint = transport?.endpointDescription) }
        jobs += scope.launch {
            while (isActive) {
                dispatch(whileOpen { device.tick(monotonicNanoTime()) } ?: break)
                delay(sessionConfiguration.deviceTickIntervalMilliseconds)
            }
        }
        jobs += scope.launch {
            while (isActive) {
                whileOpen { refreshStatus() } ?: break
                delay(sessionConfiguration.statusRefreshIntervalMilliseconds)
            }
        }
        jobs += scope.launch {
            val captureTimeMemory = FieldCallCaptureTimeMemory()
            while (isActive && !deviceCallGate.isClosed) {
                val picture = sessionPictureNow() ?: break
                val callCaptureTimesNs = captureTimeMemory.remember(picture)
                mutableStatus.update { it.copy(picture = picture, callCaptureTimesNs = callCaptureTimesNs) }
                delay(sessionConfiguration.sessionPictureRefreshIntervalMilliseconds)
            }
        }
    }

    /** A fresh picture on this phone's clocks (dumpsys, polling); null once closed. */
    fun sessionPictureNow(): FieldSessionPicture? = whileOpen { device.sessionPicture(monotonicNanoTime()) }

    /** Session-wide settings this phone runs; null before any arrive or once closed. Classifier thread. */
    fun sessionSettingsNow(): FieldSessionSettings? = whileOpen { device.sessionSettings() }

    /** Host and solo: the session region every phone reads back; ignored once closed. */
    fun publishSessionRegion(hostFix: FieldSessionRegion?) {
        whileOpen { device.publishSessionRegion(hostFix) }
    }

    /**
     * Every phone: the species whose low-score calls are listed and counted
     * apart; ignored once closed, or when a later request came in while this
     * list was made.
     */
    fun applyRegionallyUnlikelySpecies(regional: FieldRegionalPicture) {
        val request = newestUnlikelySpeciesRequest.incrementAndGet()
        // Slow on a phone, so before any device call.
        val unlikelySpeciesLabelIds = regional.unlikelySpeciesLabelIds()
        synchronized(unlikelySpeciesHandoverLock) {
            if (request != newestUnlikelySpeciesRequest.value) return
            whileOpen { device.setRegionallyUnlikelyLabels(unlikelySpeciesLabelIds, regional.unusualSpeciesReportScore, regional.region) }
        }
    }

    /** `block` on the open device, or null once closed (never on a destroyed one). Calls may overlap: see [FieldDeviceCallGate]. */
    private inline fun <T> whileOpen(block: () -> T): T? {
        if (!deviceCallGate.tryEnter()) return null
        return try {
            block()
        } finally {
            deviceCallGate.leave()
        }
    }

    override fun onCaptureBlock(block: CaptureBlock) {
        val pcm = block.samples.toPcm16LittleEndianBytes()
        val events = whileOpen { device.pushCaptureBlock(block.firstDeviceSampleIndex.toULong(), pcm) } ?: return
        for (event in events) {
            when (event) {
                is FieldStage1Event.TriggerOpened -> stage1TriggersOpened.incrementAndGet()
                is FieldStage1Event.Onset -> stage1OnsetsDetected.incrementAndGet()
                is FieldStage1Event.TriggerClosed -> Unit
                is FieldStage1Event.ClassificationWindowReady -> offerClassificationWindow(event)
            }
        }
    }

    private fun offerClassificationWindow(event: FieldStage1Event.ClassificationWindowReady) {
        classificationWindowsAnnounced.incrementAndGet()
        // Off duty: Mic-only, or every model this phone runs is covered by a
        // clump partner this window. Discarded before any PCM is copied.
        if (!event.onDuty) return
        classificationWindowsOnDuty.incrementAndGet()
        val sink = classificationSink ?: return
        // Echo every announced field: the onset fields are what the host
        // matches calls and centres clips on. Dropping them still "works"
        // but silently falls back to window-centre matching.
        val window = FieldClassificationWindow(
            firstDeviceSampleIndex = event.firstDeviceSampleIndex,
            sampleCount = event.sampleCount,
            stage1ContrastDb = event.stage1ContrastDb,
            activeBandLowHz = event.activeBandLowHz,
            activeBandHighHz = event.activeBandHighHz,
            anchorOnsetDeviceSampleIndex = event.anchorOnsetDeviceSampleIndex,
            onsetDeviceSampleIndices = event.onsetDeviceSampleIndices,
        )
        // The provider runs on the classifier thread (copy, 48→32 kHz resample
        // and decode stay off capture). The window was just announced, so it
        // is buffered for rolling_buffer_seconds − window ≫ one inference; a
        // late fetch errors in the FFI and the worker counts it.
        // Per model: 3 → 32 kHz raw, 4 → 16 kHz gain-conditioned (YAMNet).
        // Off-duty models are skipped per window (a clump partner runs them
        // under the host's thermal rota); the rest of the chain still runs.
        sink.offerClassificationWindow(window, event.offDutyClassifierModelIds.toSet()) { classifierModelId ->
            val pcm = whileOpen { device.classificationWindowPcmLeF32ForModel(event.firstDeviceSampleIndex, event.sampleCount, classifierModelId) }
            checkNotNull(pcm) { "session closed before the window was classified" }.float32LittleEndianToFloatArray()
        }
    }

    /**
     * Detections for one window (the classifier's above-threshold species;
     * never empty: `report_classification` does not filter by score). Called
     * on the classifier thread. A joiner before clock lock has no node yet,
     * so its report is refused and counted rather than queued.
     */
    fun reportClassification(window: FieldClassificationWindow, reportedSpecies: List<ScoredSpecies>) {
        if (reportedSpecies.isEmpty()) return
        val scores = reportedSpecies.map { FieldSpeciesScore(it.labelId.toUInt(), it.score) }
        val actions = try {
            // The bridge guarantees one model (label space) per call.
            whileOpen { device.reportClassification(monotonicNanoTime(), window, scores, reportedSpecies.first().classifierModelId) } ?: return
        } catch (notInSession: FieldFfiException.NotInSession) {
            classificationReportsRejected.incrementAndGet()
            recordNotice("classification not reported: ${notInSession.detail}")
            return
        }
        classificationReportsSent.incrementAndGet()
        dispatch(actions)
    }

    /**
     * A declared model failed to load (the worker never retries it): the
     * node drops it from its runnable models and the next heartbeat tells
     * the host, which re-deals that model's rota duty. Classifier thread.
     */
    fun reportClassifierModelLoadFailed(classifierModelId: UShort) {
        whileOpen { device.reportClassifierModelLoadFailed(classifierModelId) }
    }

    /** AudioRecord.getTimestamp on the device-sample-index timeline. */
    fun onCaptureTimestamp(framePosition: Long, monotonicNs: Long) {
        whileOpen { device.reportCaptureTimestamp(framePosition.toULong(), monotonicNs) }
    }

    fun onCaptureGap() {
        dispatch(whileOpen { device.reportCaptureGap(monotonicNanoTime()) } ?: return)
    }

    fun onThermalHeadroom(headroomFraction: Float) {
        dispatch(whileOpen { device.reportThermalHeadroom(monotonicNanoTime(), headroomFraction) } ?: return)
    }

    /**
     * Rotation-vector attitude (body → ENU, magnetic north). The node attaches
     * the latest fresh one to its chirp-round reports so the host can correct
     * or bound the speaker–mic geometry of each ranged pair.
     */
    fun onAttitude(quaternionWxyz: List<Float>, headingAccuracyRadians: Float?) {
        dispatch(whileOpen { device.reportAttitude(monotonicNanoTime(), quaternionWxyz, headingAccuracyRadians, false) } ?: return)
    }

    /**
     * Decimated linear acceleration and step-detector times (MONOTONIC ns):
     * the device classifies Still / Walking / Handling for heartbeats and
     * attaches the frames to clips so the host knows who moved at a call.
     */
    fun onMotion(samples: List<FieldMotionSample>, stepMonotonicNanoseconds: List<Long>) {
        val actions = try {
            whileOpen { device.reportMotion(monotonicNanoTime(), samples, stepMonotonicNanoseconds) } ?: return
        } catch (invalid: FieldFfiException.InvalidArgument) {
            recordNotice("motion samples refused: ${invalid.detail}")
            return
        }
        dispatch(actions)
    }

    /**
     * A location fix that passed the shell's accuracy gate; the node sends it
     * in every heartbeat and the host anchors the layout with it. False when
     * the device refused it: before the first capture anchor (the next fix
     * retries) or out-of-range values (recorded as a notice).
     */
    fun onGnssFix(fix: FieldLocationFix, fixMonotonicNanoseconds: Long): Boolean {
        val actions = try {
            whileOpen {
                device.reportGnssFix(
                    monotonicNanoTime(), fix.latitudeDegrees, fix.longitudeDegrees, fix.altitudeMeters?.toFloat(),
                    fix.horizontalAccuracyMeters, fixMonotonicNanoseconds,
                )
            } ?: return false
        } catch (notAnchored: FieldFfiException.NotInSession) {
            return false
        } catch (invalid: FieldFfiException.InvalidArgument) {
            recordNotice("location fix refused: ${invalid.detail}")
            return false
        }
        dispatch(actions)
        return true
    }

    private fun dispatch(actions: List<FieldDeviceAction>) {
        for (action in actions) {
            when (action) {
                is FieldDeviceAction.SendEnvelope -> transport?.send(action.recipientNodeId, action.envelope, action.isBulkTraffic)
                is FieldDeviceAction.EmitChirp -> emitChirp(action)
                is FieldDeviceAction.UserNotice -> recordDeviceNotice(action.notice)
                is FieldDeviceAction.HostRoleChanged -> mutableStatus.update { it.copy(isHost = action.isHost) }
                is FieldDeviceAction.RescoreSourceWindow -> offerRescore(action)
            }
        }
    }

    /**
     * The host asks this phone to score one source's window (package 10).
     * Exactly one answer per request: from the classifier thread, or now
     * when there is no classifier or its rescore queue is full.
     */
    private fun offerRescore(action: FieldDeviceAction.RescoreSourceWindow) {
        val answer = { result: FieldSourceRescoreResult -> reportRescore(action.requestId, action.classifierModelId, result) }
        val sink = classificationSink ?: return answer(FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE))
        val request = FieldSourceRescoreRequest(action.requestId, action.classifierModelId) {
            val pcm = whileOpen {
                device.rescoreWindowPcmLeF32ForModel(
                    action.requestId, action.firstDeviceSampleIndex, action.sampleCount, action.classifierModelId, action.maskedSpans,
                )
            }
            checkNotNull(pcm) { "session closed before the rescore ran" }
            val masked = pcm.maskedPcmLeF32.takeIf { it.isNotEmpty() }?.float32LittleEndianToFloatArray()
            FieldRescorePcm(pcm.unmaskedPcmLeF32.float32LittleEndianToFloatArray(), masked, pcm.maskedFraction)
        }
        sink.offerRescore(request, answer)
    }

    private fun reportRescore(requestId: UInt, classifierModelId: UShort, result: FieldSourceRescoreResult) {
        val actions = try {
            // Closed: the device (and the host's request) are gone, so no answer is owed.
            whileOpen {
                val now = monotonicNanoTime()
                when (result) {
                    is FieldSourceRescoreResult.Scored -> device.reportWindowRescore(
                        now, requestId, result.unmasked.map { FieldSpeciesScore(it.labelId.toUInt(), it.score) },
                        result.masked.map { FieldSpeciesScore(it.labelId.toUInt(), it.score) }, result.maskedFraction, classifierModelId,
                    )
                    is FieldSourceRescoreResult.Failed -> device.reportWindowRescoreFailed(now, requestId, result.failure)
                }
            } ?: return
        } catch (refused: FieldFfiException) {
            recordNotice("rescore $requestId not reported: $refused")
            // Scores the device refuses (wrong label space, non-finite) still owe
            // the host its one answer, so it is not left waiting out the timeout.
            if (result is FieldSourceRescoreResult.Failed) return
            reportRescore(requestId, classifierModelId, FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE))
            return
        }
        dispatch(actions)
    }

    /** Exactly one outcome per EmitChirp, also without a speaker. */
    private fun emitChirp(action: FieldDeviceAction.EmitChirp) {
        val port = playback
        if (port == null || deviceCallGate.isClosed) {
            emissionsRejected.incrementAndGet()
            whileOpen { device.reportChirpEmissionOutcome(action.emissionId, false, action.emitAtLocalNs) }
            return
        }
        port.scheduleChirpAtLocalNs(action.emissionId.toLong(), action.emitAtLocalNs, action.pcm16StereoLittleEndian) { played, firstFrameLocalNs ->
            if (played) emissionsScheduled.incrementAndGet() else emissionsRejected.incrementAndGet()
            whileOpen { device.reportChirpEmissionOutcome(action.emissionId, played, firstFrameLocalNs) }
        }
    }

    private fun recordNotice(notice: String) {
        mutableStatus.update { it.copy(noticeHistory = (it.noticeHistory + notice).takeLast(NOTICE_HISTORY_LENGTH)) }
    }

    private fun recordDeviceNotice(notice: FieldDeviceNotice) {
        // The version refusal is the one notice a user must act on, so it
        // reads as an instruction rather than an enum name.
        val noticeText = when (notice) {
            FieldDeviceNotice.PEER_RUNS_DIFFERENT_APP_BUILD -> PEER_RUNS_DIFFERENT_APP_BUILD_TEXT
            else -> notice.name
        }
        recordNotice(noticeText)
        when (notice) {
            FieldDeviceNotice.MIC_ONLY_FOR_THERMAL -> mutableStatus.update { it.copy(micOnlyForThermal = true) }
            FieldDeviceNotice.THERMAL_RECOVERED -> mutableStatus.update { it.copy(micOnlyForThermal = false) }
            else -> Unit
        }
    }

    /** Callers hold the device open ([whileOpen]). */
    private fun refreshStatus() {
        val sync = device.syncStatus()
        logNewLocalRound(sync)
        mutableStatus.update { current ->
            current.copy(
                sync = sync,
                sessionSettings = device.sessionSettings(),
                transport = transport?.counters() ?: FieldLanTransportCounters(),
                capturedSampleCount = device.nextDeviceSampleIndex().toLong(),
                stage1TriggersOpened = stage1TriggersOpened.value,
                stage1OnsetsDetected = stage1OnsetsDetected.value,
                emissionsScheduled = emissionsScheduled.value,
                emissionsRejected = emissionsRejected.value,
                classification = FieldSessionClassificationCounters(
                    windowsAnnounced = classificationWindowsAnnounced.value,
                    windowsOnDuty = classificationWindowsOnDuty.value,
                    reportsSent = classificationReportsSent.value,
                    reportsRejectedNotInSession = classificationReportsRejected.value,
                ),
            )
        }
    }

    private fun logNewLocalRound(sync: FieldSyncStatus) {
        val round = sync.lastLocalRound ?: return
        if (round.roundId == lastLoggedRoundId) return
        lastLoggedRoundId = round.roundId
        val selfSlot = round.slots.firstOrNull { it.isSelf }
        eventLog.append(FieldRunEventTypes.SESSION_ROUND) {
            put("round_id", round.roundId.toLong())
            put("self_snr_db", selfSlot?.snrDb)
            put("self_detected", selfSlot?.detected)
            put("own_emission_played", round.ownEmissionPlayed)
            put("detected_slot_count", round.slots.count { it.detected })
            put("slot_count", round.slots.size)
        }
    }

    override fun close() {
        // A call in progress keeps the device until it ends; later ones see closed.
        if (!deviceCallGate.close()) return
        jobs.forEach { it.cancel() }
        transport?.close()
    }
}

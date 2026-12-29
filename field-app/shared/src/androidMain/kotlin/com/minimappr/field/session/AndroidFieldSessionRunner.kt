package com.minimappr.field.session

import android.Manifest
import android.content.Context
import android.util.Log
import androidx.annotation.RequiresPermission
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.audio.AndroidDuplexAudioRig
import com.minimappr.field.audio.DuplexAudioStartException
import com.minimappr.field.capture.CaptureBlockSink
import com.minimappr.field.capture.FanOutCaptureBlockSink
import com.minimappr.field.capture.SilentCaptureDropCounterSnapshot
import com.minimappr.field.capture.toForcedAudioSource
import com.minimappr.field.chirplab.AndroidDeviceConditionMonitor
import com.minimappr.field.chirplab.ChirpLabCaptureSource
import com.minimappr.field.chirplab.ChirpLabWireNames
import com.minimappr.field.chirplab.fieldPlatformName
import com.minimappr.field.classify.AndroidFieldClassifierChainStageFactory
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.loadBirdnetLabelTable
import com.minimappr.field.classify.launchHostLabelNameLogging
import com.minimappr.field.classify.loadFieldSessionLabelNameLookup
import com.minimappr.field.location.AndroidGnssEventRecorder
import com.minimappr.field.location.FieldLocationStatus
import com.minimappr.field.discovery.AndroidNsdHostAdvertiser
import com.minimappr.field.discovery.AndroidNsdHostBrowser
import com.minimappr.field.models.FileBackedFieldModelStore
import com.minimappr.field.recording.DiscardingFieldRunEventLog
import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunRecording
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.transport.KtorHostWebSocketServer
import com.minimappr.field.transport.createAndroidWebSocketHttpClient
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.flow.updateAndGet
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import kotlin.coroutines.cancellation.CancellationException
import com.minimappr.field.ffi.FieldSessionTransport as FfiFieldSessionTransport

private const val LOG_TAG = "FieldSessionRunner"
private const val NSD_SERVICE_NAME_PREFIX = "minimappr-"

/** Core headroom scale: 1 = cool, 0 = throttling imminent (`ThermalConfig`). */
private const val CORE_HEADROOM_COOL = 1f

/**
 * `PowerManager.getThermalHeadroom` runs the other way (0 = no throttling,
 * 1 = severe, >1 beyond). Forwarding it raw made every cool phone look hot,
 * latched the node mic-only and took it off the classification rota.
 */
internal fun coreHeadroomFromAndroidThermalHeadroom(androidHeadroom: Float): Float =
    (CORE_HEADROOM_COOL - androidHeadroom).coerceIn(0f, CORE_HEADROOM_COOL)

/**
 * Android wiring for one session (LAN or relay) or the solo CAPTURE node:
 * transport + identity ([FieldSessionTransportOpener]), NSD, duplex audio
 * rig and the platform-neutral [FieldSessionController].
 *
 * Start order matters: every network step that can fail (relay register,
 * join-code exchange) runs before audio, so a wrong code fails cleanly with
 * a typed [SessionEntryFailure] in [entryState]. The controller (and its
 * transport) exist before capture starts, so no block reaches a missing
 * device; the duplex start then gives the device capture anchors and the
 * playback engine its first timestamp before any EmitChirp can arrive.
 *
 * Inputs come only from [parameters] (never the settings store), so a
 * scripted run keeps FFI defaults unless its extras say otherwise.
 *
 * Classification: when a member this phone would run has its model Ready
 * in the K1 store ([classifierCanRunHere]) it declares `can_classify`
 * (joining the host's duty rota) and runs the chain through a
 * [FieldSessionClassifierBridge]: solo runs its launch chain, host and
 * joiner the session settings ([sessionClassifierChainPlanSource]). Models
 * load lazily on the first on-duty window and are released at stop.
 */
class AndroidFieldSessionRunner(
    private val context: Context,
    private val configuration: FieldAppConfiguration,
    val parameters: SessionLaunchParameters,
    private val appVersion: String,
    private val chirpLabRootDirectory: File?,
    /** Model files for the chain and `available_classifier_model_ids`; refreshed at start so an adb push is seen. */
    private val modelStore: FileBackedFieldModelStore,
    /** Location and the regional flag (device preferences; never launch values). */
    private val locationInputs: FieldSessionLocationInputs = FieldSessionLocationInputs.NONE,
) {
    private val sessionConfiguration = configuration.session
    private val mutableController = MutableStateFlow<FieldSessionController?>(null)
    val controller: StateFlow<FieldSessionController?> = mutableController.asStateFlow()
    private val mutableEntryState = MutableStateFlow<SessionEntryState>(
        SessionEntryState.Preparing(SessionEntryPreparationStep.CHECKING_NETWORK, parameters.effectiveTransport),
    )

    /** Session entry for the Start flow and the `SESSION_ENTRY` dumpsys line; set before any controller exists. */
    val entryState: StateFlow<SessionEntryState> = mutableEntryState.asStateFlow()
    @Volatile private var opened: OpenedSessionTransport? = null
    private var rig: AndroidDuplexAudioRig? = null
    private var recording: FieldRunRecording? = null
    @Volatile private var gnssRecorder: AndroidGnssEventRecorder? = null
    private var advertiser: AndroidNsdHostAdvertiser? = null
    private var browser: AndroidNsdHostBrowser? = null
    /** Set once audio runs; until then [startSession] still reads every permission itself. */
    @Volatile private var captureHasStarted = false
    @Volatile private var conditionMonitor: AndroidDeviceConditionMonitor? = null
    private var classifierBridge: FieldSessionClassifierBridge? = null
    /** Owned here, not by the service scope: cancelled in [stop] before the device closes. */
    private var labelNameLoggingJob: Job? = null
    private val mutableSpeciesNames = MutableStateFlow(FieldSpeciesNameLookup.NONE)
    @Volatile private var locationAndRegion: AndroidSessionLocationAndRegion? = null
    private val mutableRegional = MutableStateFlow(FieldRegionalPicture.INACTIVE)
    private val mutableLocationStatus = MutableStateFlow<FieldLocationStatus?>(null)

    /** Regional likelihood for the live list, notification and SESSION_PICTURE. */
    val regional: StateFlow<FieldRegionalPicture> = mutableRegional.asStateFlow()

    /** Null before the run starts its location tracking. */
    val locationStatus: StateFlow<FieldLocationStatus?> = mutableLocationStatus.asStateFlow()

    /** With no model there is no bridge; a fixed ModelMissing status says so (null would read as "not started yet"). */
    private var fixedModelMissingClassifierStatus: StateFlow<FieldClassifierStatus>? = null

    /** Null only before [start] has probed the model. Set before the controller is published. */
    val classifierStatus: StateFlow<FieldClassifierStatus>? get() = classifierBridge?.status ?: fixedModelMissingClassifierStatus
    val speciesNames: StateFlow<FieldSpeciesNameLookup> = mutableSpeciesNames.asStateFlow()

    val captureSourceName: String? get() = rig?.capture?.activeAudioSourceName
    val playbackPerformanceMode: String? get() = rig?.playback?.performanceModeName

    /** Null before the rig exists. */
    val silentCaptureDropCounters: SilentCaptureDropCounterSnapshot? get() = rig?.silentDropCounters?.snapshot()

    /** Throws after recording a [SessionEntryState.Failed]; the service shows it and stops. Also from [scope], later. */
    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    suspend fun start(scope: CoroutineScope) = recordingEntryFailure { startSession(scope) }

    private suspend fun recordingEntryFailure(block: suspend () -> Unit) {
        try {
            block()
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Throwable) {
            val reason = if (failure is DuplexAudioStartException) SessionEntryFailure.AudioStartFailed(failure.message) else failure.toSessionEntryFailure()
            mutableEntryState.value = SessionEntryState.Failed(reason, parameters.effectiveTransport)
            throw failure
        }
    }

    /** Host over the relay: "new code". Throws when the relay is unreachable (the old code stays valid). */
    suspend fun reissueJoinCode() {
        val hosted = checkNotNull(opened?.relayHost) { "only a relay host has a join code" }
        hosted.joinCodes.reissue()
    }

    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    private suspend fun startSession(scope: CoroutineScope) {
        val chainJson = parameters.effectiveClassifierChainJson()
        val transportOpener = FieldSessionTransportOpener(
            sessionConfiguration, { createAndroidWebSocketHttpClient(sessionConfiguration) }, scope, ::discoverFirstLanHost,
            onPreparationStep = { step, transport -> mutableEntryState.value = SessionEntryState.Preparing(step, transport) },
            diagnosticLog = { Log.i(LOG_TAG, it) },
        )
        val openedTransport = transportOpener.open(parameters).also { opened = it }
        val identity = openedTransport.identity
        mutableEntryState.value = SessionEntryState.Preparing(SessionEntryPreparationStep.STARTING_AUDIO, parameters.effectiveTransport)
        val tuning = parameters.meshTuning()
        val runRecording = if (parameters.shadowRecording && chirpLabRootDirectory != null) {
            FieldRunRecording(File(chirpLabRootDirectory, parameters.runId), configuration.capture.captureSampleRateHz, configuration.chirpLab, scope)
        } else {
            null
        }
        recording = runRecording
        val eventLog: FieldRunEventLog = runRecording ?: DiscardingFieldRunEventLog
        lateinit var sessionController: FieldSessionController
        val deviceSink = CaptureBlockSink { block -> sessionController.onCaptureBlock(block) }
        val isSolo = parameters.role == SessionLaunchRole.SOLO_CAPTURE
        val duplexRig = AndroidDuplexAudioRig(
            context, configuration, FanOutCaptureBlockSink(listOfNotNull(deviceSink, runRecording)), eventLog,
            forcedAudioSource = ChirpLabCaptureSource.fromWireName(parameters.captureSourceWireName)?.toForcedAudioSource(),
            emissionChannelLabel = tuning.chirpOutputChannel?.let(ChirpLabWireNames::channelName) ?: MODEL_DEFAULT_CHANNEL_LABEL,
            emissionLevelDbfs = tuning.chirpPeakDbfs,
            onCaptureTimestamp = { sample -> sessionController.onCaptureTimestamp(sample.anchor.framePosition, sample.anchor.nanoTime) },
            onCaptureGap = { sessionController.onCaptureGap() },
            withPlayback = !isSolo,
        )
        rig = duplexRig
        // Store first (refreshed, so an adb push counts); everything below reads model files through it.
        val availableModelIds = withContext(Dispatchers.IO) {
            modelStore.refresh()
            availableClassifierModelIds(modelStore.members.value, chainJson)
        }
        val canClassify = classifierCanRunHere(parameters.role, chainJson, availableModelIds)
        val bridge = if (canClassify) {
            FieldSessionClassifierBridge(
                planSource = sessionClassifierChainPlanSource(parameters.role, chainJson) { sessionController.sessionSettingsNow() },
                stageFactory = AndroidFieldClassifierChainStageFactory(modelStore, configuration.classifier),
                configuration = configuration.classifier,
                eventLog = eventLog,
                birdnetRowAdmission = { mutableRegional.value.birdnetRowAdmission() },
                // A lambda, not a bound reference: a bound reference reads the lateinit controller now, before it exists.
                reportClassifierModelLoadFailed = { classifierModelId -> sessionController.reportClassifierModelLoadFailed(classifierModelId) },
            ) { window, species -> sessionController.reportClassification(window, species) }
        } else {
            fixedModelMissingClassifierStatus = MutableStateFlow(modelMissingClassifierStatus(parameters.role, chainJson, modelStore.members.value)).asStateFlow()
            null
        }
        classifierBridge = bridge
        val runLocationAndRegion = AndroidSessionLocationAndRegion(context, configuration, locationInputs) { fix, fixMonotonicNs ->
            sessionController.onGnssFix(fix, fixMonotonicNs)
        }
        locationAndRegion = runLocationAndRegion
        scope.launch { runLocationAndRegion.locationStatus.collect { mutableLocationStatus.value = it } }
        scope.launch { runLocationAndRegion.regional.collect { mutableRegional.value = it } }
        scope.launch(Dispatchers.IO) {
            // Parsed once: names and the regional check share the 8 MB CSV.
            val birdnetLabels = loadBirdnetLabelTable(modelStore)
            mutableSpeciesNames.value = loadFieldSessionLabelNameLookup(modelStore, birdnetLabels)
            runLocationAndRegion.startRegional(scope, modelStore, birdnetLabels, sessionRegionLink())
        }
        val setup = identity.deviceSetup(
            fieldPlatformName(), appVersion, configuration.node.rollingBufferSeconds,
            reportableSoundCategories = parameters.effectiveReportableSoundCategories(), canEmitChirps = !isSolo, canClassify = canClassify,
            displayName = effectiveDisplayName(),
        ).copy(
            transport = if (parameters.effectiveTransport == SessionTransportKind.CLOUD_RELAY) FfiFieldSessionTransport.CLOUD_RELAY else null,
            availableClassifierModelIds = availableModelIds,
        )
        // Hosts (and solo, a one-phone host) publish their chain; joiners follow the host's.
        val publishesSessionMembers = parameters.role != SessionLaunchRole.JOIN
        sessionController = FieldSessionController(
            setup, tuning, sessionConfiguration, openedTransport.transport, if (isSolo) null else duplexRig.playback, System::nanoTime, eventLog,
            classificationSink = bridge,
            sessionClassifierMembers = if (publishesSessionMembers) hostSessionClassifierMembers(chainJson) else null,
        )
        // Worker before capture: the first on-duty window must find it accepting.
        bridge?.start()
        mutableController.value = sessionController
        sessionController.start(scope)
        // Joiners without a model's label file read these names from the log. Only a launched host
        // logs: a joiner that takes over as host does not (host takeover is out of scope this round).
        if (parameters.role == SessionLaunchRole.HOST) {
            labelNameLoggingJob = scope.launchHostLabelNameLogging(sessionController.status.map { it.picture }, mutableSpeciesNames) { names ->
                sessionController.device.logSessionLabelNames(names)
            }
        }
        // Throws DuplexAudioStartException; the service shows it and stops.
        duplexRig.start(scope)
        followEntryState(scope, sessionController)
        openedTransport.noAnswerFromLanHost?.let { noAnswer ->
            scope.launch {
                recordingEntryFailure {
                    requireFirstAnswerFromLanHost(sessionController.status, noAnswer, sessionConfiguration.lanHostFirstAnswerTimeoutMilliseconds)
                }
            }
        }
        if (parameters.role == SessionLaunchRole.JOIN && parameters.effectiveTransport == SessionTransportKind.CLOUD_RELAY) {
            scope.launch {
                recordingEntryFailure {
                    requireAdmissionByRelayHost(sessionController.status, sessionConfiguration.relayHostAdmissionTimeoutMilliseconds)
                }
            }
        }
        // After capture: fix times map to device samples through the capture anchor.
        captureHasStarted = true
        runLocationAndRegion.startLocation()
        val transport = openedTransport.transport
        if (transport is KtorHostWebSocketServer && transport.advertisesLocally) advertise(identity, transport)
        conditionMonitor = AndroidDeviceConditionMonitor(
            context, configuration.chirpLab, eventLog, duplexRig::routedInputDescription, duplexRig::routedOutputDescription,
            onThermalHeadroom = { androidHeadroom -> sessionController.onThermalHeadroom(coreHeadroomFromAndroidThermalHeadroom(androidHeadroom)) },
            onAttitude = { quaternionWxyz, headingAccuracyRadians -> sessionController.onAttitude(quaternionWxyz, headingAccuracyRadians) },
            onMotion = { samples, stepMonotonicNanoseconds -> sessionController.onMotion(samples, stepMonotonicNanoseconds) },
        ).also { it.start(scope) }
        runRecording?.writeSessionSurvey(context, parameters, tuning, identity, duplexRig)
        gnssRecorder = runRecording?.let { AndroidGnssEventRecorder(context, configuration.chirpLab.gnssRecordingIntervalMilliseconds, it) }
            ?.also { it.start() }
    }

    /** Hosts (and solo) share their fix as the session region; every phone reads it back from the settings it runs. */
    @OptIn(ExperimentalCoroutinesApi::class)
    private fun sessionRegionLink(): FieldSessionRegionLink {
        val controllers = mutableController.filterNotNull()
        return FieldSessionRegionLink(
            publishesRegion = parameters.role != SessionLaunchRole.JOIN,
            publishSessionRegion = { hostFix -> controllers.first().publishSessionRegion(hostFix) },
            applyUnlikelySpecies = { regional -> controllers.first().applyRegionallyUnlikelySpecies(regional) },
            sessionRegions = controllers.flatMapLatest { controller -> controller.status.map { it.sessionSettings?.sessionRegion } },
        )
    }

    /** Launch extra / UI name; a scripted run without one keeps the legacy saved name, as before settings. */
    private fun effectiveDisplayName(): String =
        parameters.displayName ?: AndroidPhoneNamePreferences(context, configuration.identity).load()

    /** Entry state (and the advertised member count) from the live session from here on. */
    private fun followEntryState(scope: CoroutineScope, sessionController: FieldSessionController) {
        val transportKind = parameters.effectiveTransport ?: SessionTransportKind.LOCAL_WIFI
        val relayHost = opened?.relayHost
        val relayFacts = if (relayHost == null) {
            flowOf(null)
        } else {
            combine(relayHost.joinCodes.display, relayHost.transport.state) { _, relayState -> relayHostEntryFacts(relayHost, relayState) }
        }
        val listenPort = (opened?.transport as? KtorHostWebSocketServer)?.boundPort ?: sessionConfiguration.hostListenPort
        scope.launch {
            combine(sessionController.status, relayFacts) { status, facts ->
                runningSessionEntryState(parameters.role, transportKind, status, lanJoinAddresses(listenPort), facts)
            }.collect { state ->
                // One step: another coroutine may record a failure at any moment, and nothing may replace it.
                val shown = mutableEntryState.updateAndGet { current -> current as? SessionEntryState.Failed ?: state }
                if (shown is SessionEntryState.HostingWifi) advertiser?.updateMemberCount(shown.memberCount)
            }
        }
    }

    /** LAN host only: relay sessions are never advertised (joined by code). */
    private fun advertise(identity: FieldSessionIdentity, server: KtorHostWebSocketServer) {
        val memberCount = (mutableEntryState.value as? SessionEntryState.HostingWifi)?.memberCount ?: 1
        advertiser = AndroidNsdHostAdvertiser(context, sessionConfiguration).also {
            it.register(
                "$NSD_SERVICE_NAME_PREFIX${fieldPlatformName()}", server.boundPort, identity.nodeId, identity.sessionIdHex,
                hostDisplayName = effectiveDisplayName(), appVersion = appVersion, memberCount = memberCount,
            )
        }
    }

    /** LAN join without an address: the first NSD host found, insisting on its session id. */
    private suspend fun discoverFirstLanHost(): DiscoveredLanHostAddress {
        val found = CompletableDeferred<DiscoveredFieldHost>()
        val nsdBrowser = AndroidNsdHostBrowser(context, sessionConfiguration) { hosts -> hosts.firstOrNull()?.let(found::complete) }
        browser = nsdBrowser
        nsdBrowser.start()
        val host = withTimeoutOrNull(sessionConfiguration.nsdAutoJoinTimeoutMilliseconds) { found.await() }
        nsdBrowser.stop()
        browser = null
        host ?: throw SessionEntryFailedException(SessionEntryFailure.NoHostFound)
        Log.i(LOG_TAG, "joining NSD host ${host.serviceName} at ${host.hostAddress}:${host.port}")
        return DiscoveredLanHostAddress("${host.hostAddress}:${host.port}", host.sessionIdHex)
    }

    /** A permission was granted during the run: use it without a restart. Idempotent. */
    fun adoptGrantedPermissions() {
        // A fix delivered earlier would reach a controller that does not exist yet and has no capture anchor.
        if (!captureHasStarted) return
        locationAndRegion?.startLocation()
        gnssRecorder?.start()
        conditionMonitor?.startStepDetector()
    }

    /** Idempotent. Audio first (playback outcomes still reach the device), then device, transport and files. */
    fun stop() {
        labelNameLoggingJob?.cancel()
        labelNameLoggingJob = null
        browser?.stop()
        browser = null
        advertiser?.unregister()
        advertiser = null
        conditionMonitor?.stop()
        conditionMonitor = null
        locationAndRegion?.stop()
        locationAndRegion = null
        rig?.stop()
        rig = null
        // After capture stops (no new windows); joins the in-flight inference
        // (bounded) and the worker thread releases the model.
        classifierBridge?.stop()
        // The controller owns the transport once built; before that the opener's result does.
        val runningController = mutableController.value
        runningController?.close()
        val openedTransport = opened
        opened = null
        when {
            openedTransport?.relayHost != null -> retireRelayJoinCodeAndClose(openedTransport)
            runningController == null -> openedTransport?.close()
        }
        gnssRecorder?.stop()
        gnssRecorder = null
        recording?.close()
        recording = null
        mutableEntryState.update { current -> current as? SessionEntryState.Failed ?: SessionEntryState.Idle }
    }

    /**
     * Revokes the relay host's join code at the Worker so it cannot be
     * resolved after the session ends, then closes its HTTP client. Off the
     * caller's thread: stop() runs on the main thread and must not block on
     * HTTP; the API client's own timeout bounds it.
     */
    private fun retireRelayJoinCodeAndClose(openedTransport: OpenedSessionTransport) {
        val hosted = checkNotNull(openedTransport.relayHost)
        CoroutineScope(SupervisorJob() + Dispatchers.IO).launch {
            runCatching { hosted.retireJoinCodeAndClose() }.onFailure { Log.w(LOG_TAG, "join code retire failed: $it") }
        }
    }
}

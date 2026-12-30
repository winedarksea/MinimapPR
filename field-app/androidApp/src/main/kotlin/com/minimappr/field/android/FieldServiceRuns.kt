package com.minimappr.field.android

import android.Manifest
import android.content.Context
import androidx.annotation.RequiresPermission
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.chirplab.ChirpLabController
import com.minimappr.field.node.FieldServiceStatusBoard
import com.minimappr.field.session.AndroidFieldSessionRunner
import com.minimappr.field.session.SessionLaunchParameters
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SESSION_ENTRY_DUMPSYS_PREFIX
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.toSessionPictureJson
import com.minimappr.field.session.toSnakeCaseJson
import com.minimappr.field.session.FieldSessionLocationInputs
import com.minimappr.field.session.locationStatusJson
import com.minimappr.field.settings.updateDevicePreferences
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.coroutines.cancellation.CancellationException
import java.io.File

/** dumpsys line prefixes: the laptop scripts grep for these. */
object FieldDumpPrefixes {
    const val CHIRP_LAB_STATUS = "CHIRP_LAB_STATUS"
    const val SYNC_STATUS = "SYNC_STATUS"
    /** Phase C scorer contract: `scripts/field_app/session_picture_parsing.py`. */
    const val SESSION_PICTURE = "SESSION_PICTURE"
    /** T1 contract (`scripts/field_app/session_entry_status.py`); printed on every dump, before any controller exists. */
    const val SESSION_ENTRY = SESSION_ENTRY_DUMPSYS_PREFIX
}

/** Root for run bundles: `getExternalFilesDir("chirp_lab")` (adb-pullable, app-private). */
fun chirpLabRootDirectory(context: Context): File =
    context.getExternalFilesDir(CHIRP_LAB_DIRECTORY_NAME) ?: File(context.filesDir, CHIRP_LAB_DIRECTORY_NAME)

private const val CHIRP_LAB_DIRECTORY_NAME = "chirp_lab"

/** One mode's work inside the foreground service. */
interface FieldServiceRun {
    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    suspend fun start(scope: CoroutineScope)
    fun stop()
    fun dumpLines(): List<String>
    fun mark(label: String) = Unit

    /** A permission was granted during the run: use it without a restart. Idempotent. */
    fun adoptGrantedPermissions() = Unit
}

class ChirpLabServiceRun(
    private val controller: ChirpLabController,
    /** A field session's own end time passed with nothing having stopped it. */
    private val onExpired: () -> Unit,
) : FieldServiceRun {
    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    override suspend fun start(scope: CoroutineScope) {
        scope.launch {
            controller.status.collect { chirpLab ->
                FieldServiceStatusBoard.update { it.copy(chirpLab = chirpLab, captureSourceName = chirpLab.captureSourceName) }
            }
        }
        controller.start(scope)
        controller.parameters.sharedSchedule?.let { schedule ->
            scope.launch {
                delay(schedule.stopAtWallMilliseconds - System.currentTimeMillis())
                onExpired()
            }
        }
    }

    override fun stop() = controller.stop()

    override fun dumpLines() = listOf("${FieldDumpPrefixes.CHIRP_LAB_STATUS} ${controller.status.value.toJson()}")

    override fun mark(label: String) = controller.mark(label)

    override fun adoptGrantedPermissions() = controller.adoptGrantedPermissions()
}

/**
 * SESSION and CAPTURE (solo) modes. The runner is built in [start], once the
 * process's model store is open; its entry state goes to
 * [FieldSessionEntryBoard] from the first step (the host's join code must be
 * in dumpsys before any joiner starts).
 */
class SessionServiceRun(
    private val context: Context,
    private val configuration: FieldAppConfiguration,
    private val parameters: SessionLaunchParameters,
    private val appVersion: String,
) : FieldServiceRun {
    @Volatile private var runner: AndroidFieldSessionRunner? = null

    /** Guards [runner] / [stopped]: stop() (main thread) may land while start() is still awaiting the stores. */
    private val attachLock = Any()
    @Volatile private var stopped = false

    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    override suspend fun start(scope: CoroutineScope) {
        FieldSessionEntryBoard.publish(
            SessionEntryState.Preparing(SessionEntryPreparationStep.CHECKING_NETWORK, parameters.effectiveTransport),
        )
        val stores = FieldProcessStoreHolder.stores(context, configuration)
        val settingsStore = stores.settingsStore
        val locationInputs = FieldSessionLocationInputs(
            storedFix = settingsStore.settings.value.device.lastKnownLocation,
            flagRegionallyUnusualSpecies = settingsStore.settings
                .map { it.device.flagRegionallyUnusualSpecies }
                .stateIn(scope, SharingStarted.Eagerly, settingsStore.settings.value.device.flagRegionallyUnusualSpecies),
            persistFix = { fix -> scope.launch { settingsStore.updateDevicePreferences { it.copy(lastKnownLocation = fix) } } },
        )
        val sessionRunner = AndroidFieldSessionRunner(
            context, configuration, parameters, appVersion, chirpLabRootDirectory(context), stores.modelStore, locationInputs,
        )
        // A stop that came first already published Idle; attaching now would start a run nobody stops
        // and leave a stale "new code" handler behind.
        val attached = synchronized(attachLock) {
            if (stopped) return@synchronized false
            runner = sessionRunner
            FieldSessionEntryBoard.joinCodeReissuer = sessionRunner::reissueJoinCode
            true
        }
        // A cancellation (not a return), so the service never marks this stopped run RUNNING.
        if (!attached) throw CancellationException("session run stopped before it started")
        scope.launch { sessionRunner.entryState.collect(FieldSessionEntryBoard::publish) }
        scope.launch {
            sessionRunner.controller.collect { controller ->
                controller?.status?.collect { session ->
                    FieldServiceStatusBoard.update {
                        // A stopped run's last value must not land in the next run's fresh status.
                        if (stopped) it else it.copy(session = session, captureSourceName = sessionRunner.captureSourceName, classifier = sessionRunner.classifierStatus?.value)
                    }
                }
            }
        }
        scope.launch {
            sessionRunner.speciesNames.collect { names -> FieldServiceStatusBoard.update { it.copy(speciesNames = names) } }
        }
        scope.launch {
            sessionRunner.regional.collect { regional -> FieldServiceStatusBoard.update { it.copy(regional = regional) } }
        }
        sessionRunner.start(scope)
    }

    override fun stop() {
        val sessionRunner = synchronized(attachLock) {
            stopped = true
            FieldSessionEntryBoard.joinCodeReissuer = null
            runner
        } ?: return FieldSessionEntryBoard.publish(SessionEntryState.Idle)
        sessionRunner.stop()
        // The collector is cancelled with the run's scope; the final state (Idle or Failed) is published here.
        FieldSessionEntryBoard.publish(sessionRunner.entryState.value)
    }

    override fun dumpLines(): List<String> {
        val runner = runner ?: return emptyList()
        val controller = runner.controller.value ?: return emptyList()
        val session = controller.status.value
        val sync = runCatching { controller.device.syncStatus() }.getOrNull() ?: return emptyList()
        val json = sync.toSnakeCaseJson {
            put("session_role", runner.parameters.role.wireName)
            put("run_id", runner.parameters.runId)
            put("transport_endpoint", session.transportEndpoint)
            put("connected_peers", session.transport.connectedPeerCount)
            put("connected_browsers", session.transport.connectedBrowserCount)
            put("envelopes_sent", session.transport.envelopesSent)
            put("envelopes_received", session.transport.envelopesReceived)
            put("envelopes_dropped", session.transport.envelopesDroppedQueueFull + session.transport.envelopesDroppedUnknownRecipient)
            put("transport_last_error", session.transport.lastError)
            put("emissions_scheduled", session.emissionsScheduled)
            put("emissions_rejected", session.emissionsRejected)
            put("captured_samples", session.capturedSampleCount)
            put("capture_source", runner.captureSourceName)
            put("playback_performance_mode", runner.playbackPerformanceMode)
            runner.silentCaptureDropCounters?.let { counters ->
                put("silent_gaps_reported", counters.silentGapsReported)
                put("timestamp_outliers_discarded", counters.timestampOutliersDiscarded)
                put("last_silent_gap_missing_ms", counters.lastSilentGapMissingMilliseconds)
            }
            runner.locationStatus.value?.let { location -> putObject("location") { locationStatusJson(location, System.currentTimeMillis()) } }
            putStrings("notices", session.noticeHistory)
        }
        val pictureJson = runCatching { controller.sessionPictureNow() }.getOrNull()?.toSessionPictureJson(runner.classifierStatus?.value, runner.speciesNames.value, session, runner.regional.value)
        return listOfNotNull("${FieldDumpPrefixes.SYNC_STATUS} $json", pictureJson?.let { "${FieldDumpPrefixes.SESSION_PICTURE} $it" })
    }

    override fun mark(label: String) = Unit

    /** Null runner: it is still starting and reads the permissions itself. */
    override fun adoptGrantedPermissions() {
        runner?.adoptGrantedPermissions()
    }
}

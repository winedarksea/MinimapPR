package com.minimappr.field.android

import android.Manifest
import android.annotation.SuppressLint
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationManagerCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.chirplab.ChirpLabController
import com.minimappr.field.classify.sessionSpeciesNames
import com.minimappr.field.heard.HeardSessionCollector
import com.minimappr.field.location.FieldLocationPermission
import com.minimappr.field.location.fieldLocationPermission
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatusBoard
import com.minimappr.field.permissions.FieldForegroundServiceType
import com.minimappr.field.permissions.foregroundServiceTypesFor
import com.minimappr.field.permissions.foregroundServiceTypesToAdopt
import com.minimappr.field.session.SessionLaunchParameters
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPermission
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.toSessionEntryDumpsysLine
import com.minimappr.field.ui.FieldSoundAlertPolicy
import com.minimappr.field.ui.FieldSoundAlertPost
import com.minimappr.field.ui.NotificationSpeciesSummary
import com.minimappr.field.ui.notificationSpecies
import com.minimappr.field.ui.rendersSameAs
import com.minimappr.field.ui.soundAlerts
import com.minimappr.field.ui.withAgeText
import java.io.FileDescriptor
import java.io.PrintWriter
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.dropWhile
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

private const val LOG_TAG = "FieldCaptureService"
private const val WAKE_LOCK_TAG = "minimappr:field-run"
private const val WIFI_LOCK_TAG = "minimappr:field-session"
private const val MILLISECONDS_PER_SECOND = 1_000L

/**
 * Foreground service for every Field mode (CAPTURE | CHIRP_LAB | SESSION).
 *
 * Lifecycle: started from the foreground activity (Android 14+ refuses a
 * microphone FGS started from the background), promoted with
 * startForeground immediately, torn down on the Stop action / stopService.
 * A new start request replaces the running run. START_NOT_STICKY: an OS
 * restart without a visible activity could not reopen the mic anyway.
 *
 * Screen-locked runs: FGS types microphone|mediaPlayback plus a partial wake
 * lock keep capture and the continuous AudioTrack alive; SESSION also holds
 * Wi-Fi locks against power-save latency spikes.
 *
 * `dumpsys activity service .../.FieldCaptureForegroundService` prints
 * `FIELD_SERVICE`, `SESSION_ENTRY` and `CHIRP_LAB_STATUS` / `SYNC_STATUS` /
 * `SESSION_PICTURE` lines for the laptop scripts.
 */
class FieldCaptureForegroundService : Service() {
    private val appConfiguration = FieldAppConfiguration()
    private var serviceScope: CoroutineScope? = null
    private var soundAlertJob: Job? = null
    private var activeRun: FieldServiceRun? = null
    private var activeMode: FieldServiceMode? = null
    private var heardSessionCollector: HeardSessionCollector? = null
    private var promotedTypes: Set<FieldForegroundServiceType> = emptySet()
    private var notificationsWereShown = false
    /** What the notification says, for posts that must not change it. */
    @Volatile private var notificationSpecies: NotificationSpeciesSummary? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private val wifiLocks = mutableListOf<WifiManager.WifiLock>()
    private val mainThreadHandler = Handler(Looper.getMainLooper())

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        activeInstance = this
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP_CAPTURE) {
            stopSelf()
            return START_NOT_STICKY
        }
        val request = parseFieldLaunchRequest(intent?.extras, appConfiguration)
            ?: FieldLaunchRequest.Capture(defaultSoloLaunchParameters(appConfiguration))
        if (activeRun != null) stopActiveRun()
        FieldServiceStatusBoard.update {
            it.copy(serviceState = FieldCaptureServiceState.STARTING, mode = request.mode, failureReason = null, chirpLab = null, session = null)
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            request.sessionParametersOrNull()?.let { parameters ->
                FieldSessionEntryBoard.publish(
                    SessionEntryState.Failed(SessionEntryFailure.PermissionDenied(SessionEntryPermission.MICROPHONE), parameters.effectiveTransport),
                )
            }
            failAndStop("RECORD_AUDIO not granted")
            return START_NOT_STICKY
        }
        FieldCaptureNotification.ensureChannel(this)
        notificationSpecies = null
        try {
            promoteToForeground(foregroundServiceTypesFor(request.mode, locationIsGranted()))
        } catch (securityOrStateException: RuntimeException) {
            failAndStop("startForeground refused: ${securityOrStateException.message}")
            return START_NOT_STICKY
        }
        startRun(request)
        return START_NOT_STICKY
    }

    private fun foregroundTypeFor(types: Set<FieldForegroundServiceType>): Int = types.fold(0) { combined, type ->
        combined or when (type) {
            FieldForegroundServiceType.MICROPHONE -> ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            FieldForegroundServiceType.MEDIA_PLAYBACK -> ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK
            FieldForegroundServiceType.LOCATION -> ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION
        }
    }

    private fun locationIsGranted() = fieldLocationPermission(this) != FieldLocationPermission.NONE

    private fun promoteToForeground(types: Set<FieldForegroundServiceType>) {
        ServiceCompat.startForeground(
            this, FieldCaptureNotification.NOTIFICATION_ID, FieldCaptureNotification.build(this, notificationSpecies), foregroundTypeFor(types),
        )
        promotedTypes = types
        notificationsWereShown = NotificationManagerCompat.from(this).areNotificationsEnabled()
    }

    /**
     * A permission was granted (or the app came back to the front) during
     * the run: take on the location type, show the notification and start
     * the sensors, all without touching the run. Called with the activity
     * visible: Android 14+ refuses a location or microphone promotion from
     * the background. Does nothing when there is nothing new. Main thread.
     */
    fun adoptGrantedPermissions() {
        val run = activeRun ?: return
        val mode = activeMode ?: return
        val newTypes = foregroundServiceTypesToAdopt(promotedTypes, mode, locationIsGranted())
        val notificationsAreNew = !notificationsWereShown && NotificationManagerCompat.from(this).areNotificationsEnabled()
        if (newTypes != null || notificationsAreNew) {
            try {
                promoteToForeground(newTypes ?: promotedTypes)
            } catch (refused: RuntimeException) {
                // The run goes on with the types it has; the next return to the app tries again.
                Log.w(LOG_TAG, "re-promotion to $newTypes refused: ${refused.message}")
                return
            }
        }
        run.adoptGrantedPermissions()
    }

    private fun createRun(request: FieldLaunchRequest): FieldServiceRun = when (request) {
        is FieldLaunchRequest.ChirpLab ->
            ChirpLabServiceRun(ChirpLabController(this, appConfiguration, request.parameters, chirpLabRootDirectory(this))) {
                mainThreadHandler.post { stopSelf() }
            }
        is FieldLaunchRequest.Session -> SessionServiceRun(this, appConfiguration, request.parameters, BuildConfig.VERSION_NAME)
        is FieldLaunchRequest.Capture -> SessionServiceRun(this, appConfiguration, request.parameters, BuildConfig.VERSION_NAME)
    }

    private fun FieldLaunchRequest.sessionParametersOrNull(): SessionLaunchParameters? = when (this) {
        is FieldLaunchRequest.Session -> parameters
        is FieldLaunchRequest.Capture -> parameters
        is FieldLaunchRequest.ChirpLab -> null
    }

    private fun startRun(request: FieldLaunchRequest) {
        // Any failure inside the run (capture read, FFI error, tick) must stop
        // the service visibly, not crash the process from a worker thread.
        lateinit var scope: CoroutineScope
        val failureHandler = CoroutineExceptionHandler { _, failure ->
            Log.e(LOG_TAG, "run coroutine failed", failure)
            mainThreadHandler.post { if (serviceScope === scope) failAndStop("${request.mode.wireName} failed: $failure") }
        }
        scope = CoroutineScope(SupervisorJob() + Dispatchers.Default + failureHandler)
        serviceScope = scope
        FieldHeardSessionHolder.keeper(this).onRunStarted()
        val run = try {
            createRun(request)
        } catch (setupFailure: RuntimeException) {
            failAndStop("setup rejected: ${setupFailure.message}")
            return
        }
        activeRun = run
        activeMode = request.mode
        acquireLocks(request.mode)
        if (request !is FieldLaunchRequest.ChirpLab) {
            val collector = HeardSessionCollector(appConfiguration.heardSession, appConfiguration.liveView, startedAtUnixMs = System.currentTimeMillis())
            heardSessionCollector = collector
            scope.launch { collectHeardCalls(collector) }
            scope.launch {
                combine(FieldServiceStatusBoard.status, FieldSessionEntryBoard.state) { status, entryState -> Triple(status.serviceState, status.mode, entryState) }
                    .distinctUntilChanged()
                    .collect { (serviceState, mode, entryState) -> collector.follow(serviceState, mode, entryState) }
            }
        }
        scope.launch { postNewestSpeciesToNotification() }
        soundAlertPolicy.start()
        soundAlertJob = scope.launch { postSoundAlertsToNotifications() }
        scope.launch {
            startWithCheckedPermission(run, scope)
            Log.i(LOG_TAG, "${request.mode.wireName} running")
            FieldServiceStatusBoard.update { it.copy(serviceState = FieldCaptureServiceState.RUNNING) }
        }
    }

    /** For the list shown after Stop. Here rather than in the screen, so that it goes on while the phone is locked. */
    private suspend fun collectHeardCalls(collector: HeardSessionCollector) {
        FieldServiceStatusBoard.status.collect { collector.absorb(it, System.currentTimeMillis()) }
    }

    /** Before the service reports STOPPED, so that the app goes from Live to the list and not past Start. */
    private fun publishHeardSession() {
        val collector = heardSessionCollector ?: return
        heardSessionCollector = null
        collector.finish(FieldServiceStatusBoard.status.value, System.currentTimeMillis())?.let(FieldHeardSessionHolder.keeper(this)::onRunEnded)
    }

    /**
     * Re-posts the notification when Live's headline call (or its bearing)
     * changes or leaves the picture (back to the idle text), and on an age
     * ticker so "just now" moves on to "1 min ago" even when no new bird
     * arrives. The age is worded from the freshest
     * call time, and the post is distinct on the rendered title and text
     * only: the call time shifts on every clock-model refit, which must not
     * re-post an unchanged notification.
     */
    private suspend fun postNewestSpeciesToNotification() {
        val ageRefreshMilliseconds = appConfiguration.liveView.notificationAgeRefreshSeconds * MILLISECONDS_PER_SECOND
        val ageTicks = flow {
            while (true) {
                emit(Unit)
                delay(ageRefreshMilliseconds)
            }
        }
        val newestBirds = FieldServiceStatusBoard.status
            .map { status -> status.notificationSpecies(appConfiguration.liveView) }
            .distinctUntilChanged()
            .dropWhile { it == null } // startForeground already posted the idle text
        combine(newestBirds, ageTicks) { newestBird, _ ->
            newestBird?.withAgeText(FieldServiceStatusBoard.status.value.session?.picture?.sessionTimeNs)
        }
            .distinctUntilChanged { previous, next -> previous.rendersSameAs(next) }
            .collect { worded ->
                notificationSpecies = worded
                FieldCaptureNotification.update(this, worded)
            }
    }

    /** Drones and gunshots of the categories the session reports, on the alerting channel (birds stay on the silent one). */
    private suspend fun postSoundAlertsToNotifications() {
        FieldServiceStatusBoard.status
            .map { status ->
                val session = status.session
                val categories = session?.sessionSettings?.reportableSoundCategories.orEmpty()
                session?.picture?.soundAlerts(status.sessionSpeciesNames(), categories, appConfiguration.liveView).orEmpty()
            }
            .distinctUntilChanged()
            .collect { alerts ->
                for (alert in alerts) {
                    // Decide and post under the policy lock: stopActiveRun's cancel cannot slip between them.
                    soundAlertPolicy.decideAndPost(alert, System.currentTimeMillis()) { post ->
                        FieldCaptureNotification.postSoundAlert(this, alert, audible = post == FieldSoundAlertPost.AUDIBLE)
                    }
                }
            }
    }

    @SuppressLint("MissingPermission") // RECORD_AUDIO checked in onStartCommand
    private suspend fun startWithCheckedPermission(run: FieldServiceRun, scope: CoroutineScope) = run.start(scope)

    private fun acquireLocks(mode: FieldServiceMode) {
        if (mode == FieldServiceMode.CAPTURE) return
        val powerManager = getSystemService(PowerManager::class.java)
        wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG).apply {
            setReferenceCounted(false)
            acquire()
        }
        if (mode != FieldServiceMode.SESSION) return
        val wifiManager = applicationContext.getSystemService(WifiManager::class.java)
        // LOW_LATENCY only applies while foreground + screen on; HIGH_PERF
        // still disables power save on pre-34 releases (the A03s) when locked.
        @Suppress("DEPRECATION")
        val modes = listOf(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, WifiManager.WIFI_MODE_FULL_HIGH_PERF)
        modes.forEach { lockMode ->
            wifiLocks += wifiManager.createWifiLock(lockMode, WIFI_LOCK_TAG).apply {
                setReferenceCounted(false)
                acquire()
            }
        }
    }

    private fun releaseLocks() {
        wakeLock?.takeIf { it.isHeld }?.release()
        wakeLock = null
        wifiLocks.forEach { if (it.isHeld) it.release() }
        wifiLocks.clear()
    }

    private val soundAlertPolicy by lazy {
        FieldSoundAlertPolicy(appConfiguration.liveView.soundAlertMinimumAudibleIntervalSeconds * MILLISECONDS_PER_SECOND)
    }

    private fun stopActiveRun() {
        // Order: the run stops audio before its device / files close.
        activeRun?.stop()
        activeRun = null
        activeMode = null
        publishHeardSession()
        // Collector first, then its notifications; the policy lock orders a post already in flight before the cancel.
        soundAlertJob?.cancel()
        soundAlertJob = null
        serviceScope?.cancel()
        serviceScope = null
        soundAlertPolicy.stop { FieldCaptureNotification.cancelSoundAlerts(this) }
        releaseLocks()
    }

    fun markRun(label: String) {
        activeRun?.mark(label)
    }

    private fun failAndStop(reason: String) {
        Log.e(LOG_TAG, reason)
        FieldServiceStatusBoard.update { current ->
            current.copy(
                serviceState = FieldCaptureServiceState.FAILED,
                failureReason = reason,
                chirpLab = current.chirpLab?.copy(running = false, failure = reason),
            )
        }
        stopSelf()
    }

    override fun dump(fd: FileDescriptor?, writer: PrintWriter, args: Array<out String>?) {
        val status = FieldServiceStatusBoard.status.value
        writer.println("FIELD_SERVICE {\"state\":\"${status.serviceState}\",\"mode\":\"${status.mode?.wireName}\"}")
        // Every dump, run or not: a relay host's join code is needed before its controller exists.
        writer.println(FieldSessionEntryBoard.state.value.toSessionEntryDumpsysLine())
        activeRun?.dumpLines()?.forEach(writer::println)
        if (activeRun == null) status.chirpLab?.let { writer.println("${FieldDumpPrefixes.CHIRP_LAB_STATUS} ${it.toJson()}") }
    }

    override fun onDestroy() {
        stopActiveRun()
        activeInstance = null
        FieldServiceStatusBoard.update { current ->
            if (current.serviceState == FieldCaptureServiceState.FAILED) current
            else current.copy(serviceState = FieldCaptureServiceState.STOPPED)
        }
        super.onDestroy()
    }

    companion object {
        private const val ACTION_STOP_CAPTURE = "com.minimappr.field.action.STOP_CAPTURE"

        /** Same-process handle for the debug receiver's MARK command. */
        @Volatile
        var activeInstance: FieldCaptureForegroundService? = null
            private set

        fun start(context: Context, launchExtras: Bundle? = null) {
            val intent = Intent(context, FieldCaptureForegroundService::class.java)
            launchExtras?.let(intent::putExtras)
            ContextCompat.startForegroundService(context, intent)
        }

        fun stopIntent(context: Context): Intent =
            Intent(context, FieldCaptureForegroundService::class.java).setAction(ACTION_STOP_CAPTURE)

        fun stop(context: Context) {
            context.stopService(Intent(context, FieldCaptureForegroundService::class.java))
        }
    }
}

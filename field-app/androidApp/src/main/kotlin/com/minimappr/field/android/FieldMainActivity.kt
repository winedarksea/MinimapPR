package com.minimappr.field.android

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.os.PowerManager
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.lifecycle.lifecycleScope
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.chirplab.ChirpLabRunParameters
import com.minimappr.field.discovery.AndroidNsdHostBrowser
import com.minimappr.field.ffi.fieldFfiSurfaceVersion
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceStatusBoard
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.permissions.permissionsRequiredToEnter
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.session.SessionLaunchRole
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPermission
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.withoutAbandonedPermissionWait
import com.minimappr.field.session.sessionLaunchParametersFromSettings
import com.minimappr.field.ui.FieldApp
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.settings.RustClassifierChainEditor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

private const val LOG_TAG = "FieldMainActivity"
private const val SCREEN_WAKE_LOCK_TAG = "minimappr:launch-wake"
private const val SCREEN_WAKE_HOLD_MILLISECONDS = 3_000L
/** Saved-state keys for launches still waiting on a permission answer or window focus. */
private const val SAVED_PENDING_LAUNCH_EXTRAS_KEY = "field_pending_launch_extras"
private const val SAVED_LAUNCH_IS_ATTENDED_KEY = "field_launch_is_attended"
private const val SAVED_LAUNCH_AWAITING_FOCUS_EXTRAS_KEY = "field_launch_awaiting_focus_extras"

/**
 * Hosts the shared Compose UI, owns the permission flow, and forwards
 * launch-intent extras (`am start --es mode ...`, the laptop script
 * contract, debug builds only: [ExternalLaunchGate]) to the foreground
 * service, which must start while we are visible. Also runs the NSD browser behind Join's session list.
 *
 * Process services: the settings and model stores are opened once per
 * process ([FieldProcessStoreHolder]); the content is set once they are, so
 * every UI-started run is built from the saved settings. Script launches
 * (extras) never wait for them and never read them.
 */
class FieldMainActivity : ComponentActivity() {
    private val appConfiguration = FieldAppConfiguration()
    private val discoveredHosts = MutableStateFlow<List<DiscoveredFieldHost>>(emptyList())
    private val externalLaunchGate = ExternalLaunchGate(logLine = { Log.i(LOG_TAG, it) })
    private var processStores: FieldProcessStores? = null
    private var hostBrowser: AndroidNsdHostBrowser? = null
    private var pendingLaunch: FieldLaunchRequest? = null
    private var launchAwaitingFocus: FieldLaunchRequest? = null

    /** False for a script launch: nobody is there to answer more than the microphone dialog. */
    private var launchIsAttended = true
    private lateinit var permissionFlow: FieldPermissionFlow
    private var localNetworkWasUsable = false

    private val permissionRequest =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { answers ->
            permissionFlow.onSystemAnswer(fieldPermissionAnswers(answers))
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        launchIsAttended = savedInstanceState?.getBoolean(SAVED_LAUNCH_IS_ATTENDED_KEY, true) ?: true
        permissionFlow = createPermissionFlow()
        localNetworkWasUsable = permissionFlow.state.value.standingOf(FieldRuntimePermission.LOCAL_NETWORK).isUsable
        // Transparent bars whose icon colour follows the system dark mode,
        // as the window theme (Theme.MinimapprField) and the UI theme do.
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.auto(Color.TRANSPARENT, Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.auto(Color.TRANSPARENT, Color.TRANSPARENT),
        )
        // Loading the Rust library here surfaces a missing/mismatched .so at
        // launch instead of at the first capture block.
        val ffiSurfaceVersion = fieldFfiSurfaceVersion().toLong()
        val nsdBrowser = AndroidNsdHostBrowser(this, appConfiguration.session) { hosts -> discoveredHosts.value = hosts }.also { it.start() }
        hostBrowser = nsdBrowser
        lifecycleScope.launch {
            val stores = FieldProcessStoreHolder.stores(this@FieldMainActivity, appConfiguration)
            processStores = stores
            // Built once the stores open; handed to the shared UI ([FieldAppServices] contract).
            val services = buildAppServices(stores, nsdBrowser)
            setContent {
                val serviceStatus by FieldServiceStatusBoard.status.collectAsState()
                val hosts by discoveredHosts.collectAsState()
                FieldApp(
                    serviceStatus, ffiSurfaceVersion, hosts, uiActions(), services, appConfiguration.liveView,
                    platformBackHandler = { enabled, onBack -> BackHandler(enabled, onBack) },
                )
            }
        }
        if (savedInstanceState != null) {
            // A rotation while the permission dialog is up must not drop the launch: the result
            // arrives at this new instance, and the Start flow would otherwise sit in Preparing.
            pendingLaunch = savedInstanceState.getBundle(SAVED_PENDING_LAUNCH_EXTRAS_KEY)?.let { parseFieldLaunchRequest(it, appConfiguration) }
            pendingLaunch?.let { permissionFlow.restoreEntry(permissionsRequiredToEnter(it.sessionTransport(), launchIsAttended)) }
            launchAwaitingFocus = savedInstanceState.getBundle(SAVED_LAUNCH_AWAITING_FOCUS_EXTRAS_KEY)?.let { parseFieldLaunchRequest(it, appConfiguration) }
        }
        // The board outlives an activity discarded with its prompt open.
        val aStartIsWaiting = pendingLaunch != null || launchAwaitingFocus != null
        val entryState = FieldSessionEntryBoard.state.value
        val currentEntryState = entryState.withoutAbandonedPermissionWait(aStartIsWaiting)
        // Only on a change: a running service publishes to the board from its own threads.
        if (currentEntryState != entryState) FieldSessionEntryBoard.publish(currentEntryState)
        if (savedInstanceState == null) handleLaunchIntent(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(SAVED_LAUNCH_IS_ATTENDED_KEY, launchIsAttended)
        // Not a cancelled one: it would come back as a prompt nobody asked for.
        pendingLaunch?.takeIf { permissionFlow.entryIsWaiting }?.let { outState.putBundle(SAVED_PENDING_LAUNCH_EXTRAS_KEY, it.toExtras()) }
        launchAwaitingFocus?.let { outState.putBundle(SAVED_LAUNCH_AWAITING_FOCUS_EXTRAS_KEY, it.toExtras()) }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleLaunchIntent(intent)
    }

    private fun handleLaunchIntent(intent: Intent?) {
        val request = externalLaunchGate.admit(intent?.extras) { parseFieldLaunchRequest(it, appConfiguration) } ?: return
        // Script launches often hit a dozing phone, and a microphone FGS may
        // only start while we are really visible ("top sleeping" is refused):
        // show over the keyguard, wake the screen, start on window focus.
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        wakeScreenBriefly()
        launchAwaitingFocus = request
        launchIsAttended = false
        if (hasWindowFocus() && getSystemService(PowerManager::class.java).isInteractive) startPendingLaunch()
    }

    @Suppress("DEPRECATION") // ACQUIRE_CAUSES_WAKEUP needs a screen lock level; no replacement for a one-shot wake.
    private fun wakeScreenBriefly() {
        val powerManager = getSystemService(PowerManager::class.java)
        if (powerManager.isInteractive) return
        powerManager.newWakeLock(PowerManager.SCREEN_DIM_WAKE_LOCK or PowerManager.ACQUIRE_CAUSES_WAKEUP, SCREEN_WAKE_LOCK_TAG)
            .acquire(SCREEN_WAKE_HOLD_MILLISECONDS)
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) startPendingLaunch()
    }

    private fun startPendingLaunch() {
        val request = launchAwaitingFocus ?: return
        launchAwaitingFocus = null
        enter(request)
    }

    private fun buildAppServices(stores: FieldProcessStores, nsdBrowser: AndroidNsdHostBrowser) = FieldAppServices(
        sessionEntry = AndroidSessionEntryCoordinator(
            this, appConfiguration, stores.settingsStore, nsdBrowser.discoveredSessions,
            launchSession = ::startWhenPermitted,
            stopSession = { FieldCaptureForegroundService.stop(this) },
            scope = lifecycleScope,
        ),
        settingsStore = stores.settingsStore,
        modelStore = stores.modelStore,
        settingsValidator = stores.settingsValidator,
        classifierChainEditor = RustClassifierChainEditor,
        permissions = permissionFlow,
        heardSessions = FieldHeardSessionHolder.keeper(this),
        clockText = AndroidClockText(this),
        appVersionText = "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})",
    )

    private fun uiActions() = FieldAppActions(
        onStartCapture = { startWhenPermitted(FieldLaunchRequest.Capture(settingsLaunchParameters(SessionLaunchRole.SOLO_CAPTURE, defaultRunId("capture")))) },
        onStopService = { FieldCaptureForegroundService.stop(this) },
        onStartChirpLab = { role ->
            val parameters = ChirpLabRunParameters.defaults(appConfiguration.chirpLab, defaultRunId("chirp-${role.wireName}"), role)
            startWhenPermitted(FieldLaunchRequest.ChirpLab(parameters))
        },
        onHostSession = { startWhenPermitted(sessionRequest(SessionLaunchRole.HOST)) },
        onJoinDiscoveredHost = { host ->
            startWhenPermitted(sessionRequest(SessionLaunchRole.JOIN, "${host.hostAddress}:${host.port}", host.sessionIdHex))
        },
        onJoinTypedAddress = { address -> startWhenPermitted(sessionRequest(SessionLaunchRole.JOIN, address.trim(), null)) },
        // onEnsurePermissionsForSessionEntry keeps its default (proceed): the coordinator's launch is
        // startWhenPermitted, whose permission flow explains and asks before the service starts.
    )

    private fun sessionRequest(role: SessionLaunchRole, hostAddress: String? = null, sessionIdHex: String? = null) =
        FieldLaunchRequest.Session(
            settingsLaunchParameters(role, defaultRunId("session-${role.wireName}")).copy(
                hostAddress = hostAddress,
                expectedSessionIdHex = sessionIdHex,
            ),
        )

    /** Content is set only after the stores open, so every UI action finds them. */
    private fun settingsLaunchParameters(role: SessionLaunchRole, runId: String) =
        sessionLaunchParametersFromSettings(checkNotNull(processStores).settingsStore.settings.value, role, runId)

    /** A start from the screen: required permissions are explained and asked first, optional ones never. */
    private fun startWhenPermitted(request: FieldLaunchRequest) {
        launchIsAttended = true
        enter(request)
    }

    private fun enter(request: FieldLaunchRequest) {
        pendingLaunch = request
        permissionFlow.beginEntry(permissionsRequiredToEnter(request.sessionTransport(), launchIsAttended), launchIsAttended)
    }

    private fun createPermissionFlow() = FieldPermissionFlow(
        AndroidFieldPermissionPlatform(this) { permissionRequest.launch(it) },
        runIsAttended = launchIsAttended,
        onEntryPermitted = {
            pendingLaunch?.let { launch ->
                pendingLaunch = null
                // An earlier refusal's failure screen would otherwise flash until the service reports.
                if (FieldSessionEntryBoard.state.value is SessionEntryState.Failed) {
                    FieldSessionEntryBoard.publish(SessionEntryState.Preparing(SessionEntryPreparationStep.REQUESTING_PERMISSIONS, launch.sessionTransport()))
                }
                startService(launch)
            }
        },
        onUnattendedEntryRefused = {
            // Only the microphone is ever required of a script launch; SESSION_ENTRY must say why nothing started.
            pendingLaunch?.takeIf { it !is FieldLaunchRequest.ChirpLab }?.let { launch ->
                FieldSessionEntryBoard.publish(
                    SessionEntryState.Failed(SessionEntryFailure.PermissionDenied(SessionEntryPermission.MICROPHONE), launch.sessionTransport()),
                )
            }
        },
        onStandingsRefreshed = ::useNewlyGrantedPermissions,
    )

    private fun useNewlyGrantedPermissions() {
        FieldCaptureForegroundService.activeInstance?.adoptGrantedPermissions()
        val localNetworkIsUsable = permissionFlow.state.value.standingOf(FieldRuntimePermission.LOCAL_NETWORK).isUsable
        if (localNetworkIsUsable && !localNetworkWasUsable) {
            // Discovery that began without the permission found nothing and does not recover by itself.
            hostBrowser?.stop()
            hostBrowser?.start()
        }
        localNetworkWasUsable = localNetworkIsUsable
    }

    override fun onResume() {
        super.onResume()
        permissionFlow.onReturnToApp()
    }

    private fun startService(request: FieldLaunchRequest) {
        try {
            FieldCaptureForegroundService.start(this, request.toExtras())
        } catch (notAllowed: IllegalStateException) {
            // ForegroundServiceStartNotAllowedException: we were not visible
            // yet; retry on the next window focus.
            launchAwaitingFocus = request
            FieldServiceStatusBoard.update {
                it.copy(serviceState = FieldCaptureServiceState.FAILED, mode = request.mode, failureReason = "service start refused: ${notAllowed.message}")
            }
        }
    }

    override fun onDestroy() {
        hostBrowser?.stop()
        hostBrowser = null
        super.onDestroy()
    }
}

private fun FieldLaunchRequest.sessionTransport() = when (this) {
    is FieldLaunchRequest.Session -> parameters.effectiveTransport
    is FieldLaunchRequest.Capture -> parameters.effectiveTransport
    is FieldLaunchRequest.ChirpLab -> null
}

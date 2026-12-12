package com.minimappr.field.android

import androidx.activity.compose.BackHandler
import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.graphics.Color
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.chirplab.ChirpLabRunParameters
import com.minimappr.field.discovery.AndroidNsdHostBrowser
import com.minimappr.field.ffi.fieldFfiSurfaceVersion
import com.minimappr.field.location.FieldLocationPermission
import com.minimappr.field.location.fieldLocationPermission
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceStatusBoard
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.session.SessionLaunchRole
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPermission
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.sessionLaunchParametersFromSettings
import com.minimappr.field.ui.FieldApp
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.settings.RustClassifierChainEditor
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.MutableStateFlow

/** Android 17 local-network permission; a string because compileSdk 36 has no constant. */
private const val ACCESS_LOCAL_NETWORK_PERMISSION = "android.permission.ACCESS_LOCAL_NETWORK"
private const val FIRST_SDK_WITH_LOCAL_NETWORK_PERMISSION = 37
private const val SCREEN_WAKE_LOCK_TAG = "minimappr:launch-wake"
private const val SCREEN_WAKE_HOLD_MILLISECONDS = 3_000L
/** Saved-state keys for launches still waiting on a permission answer or window focus. */
private const val SAVED_PENDING_LAUNCH_EXTRAS_KEY = "field_pending_launch_extras"
private const val SAVED_LAUNCH_AWAITING_FOCUS_EXTRAS_KEY = "field_launch_awaiting_focus_extras"

/**
 * Hosts the shared Compose UI, asks for runtime permissions, and forwards
 * launch-intent extras (`am start --es mode ...`, the laptop script
 * contract) to the foreground service, which must start while we are
 * visible. Also runs the NSD browser behind Join's session list.
 *
 * Process services: the settings and model stores are opened once per
 * process ([FieldProcessStoreHolder]); the content is set once they are, so
 * every UI-started run is built from the saved settings. Script launches
 * (extras) never wait for them and never read them.
 */
class FieldMainActivity : ComponentActivity() {
    private val appConfiguration = FieldAppConfiguration()
    private val discoveredHosts = MutableStateFlow<List<DiscoveredFieldHost>>(emptyList())
    private var processStores: FieldProcessStores? = null
    private var hostBrowser: AndroidNsdHostBrowser? = null
    private var pendingLaunch: FieldLaunchRequest? = null
    private var launchAwaitingFocus: FieldLaunchRequest? = null

    /** Location is optional: asked once per activity, and a denial (or approximate-only) never blocks a run. */
    private var locationPermissionRequested = false

    /**
     * Fine and coarse together, so the system dialog offers "approximate":
     * that is a complete answer (regional check works, the mesh gets no
     * fix). Nothing when either is already held or it was asked already.
     */
    private fun locationPermissionsToAsk(): List<String> =
        if (locationPermissionRequested || fieldLocationPermission(this) != FieldLocationPermission.NONE) {
            emptyList()
        } else {
            listOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
        }

    /** Step detector access is optional too: without it a walking phone reads as Handling, not Walking. Asked once. */
    private var activityRecognitionRequested = false

    private fun activityRecognitionToAsk(): List<String> =
        if (activityRecognitionRequested || checkSelfPermission(Manifest.permission.ACTIVITY_RECOGNITION) == PackageManager.PERMISSION_GRANTED) {
            emptyList()
        } else {
            listOf(Manifest.permission.ACTIVITY_RECOGNITION)
        }

    private val requiredRuntimePermissions: Array<String> get() = buildList {
        add(Manifest.permission.RECORD_AUDIO)
        add(Manifest.permission.POST_NOTIFICATIONS)
        if (Build.VERSION.SDK_INT >= FIRST_SDK_WITH_LOCAL_NETWORK_PERMISSION) add(ACCESS_LOCAL_NETWORK_PERMISSION)
    }.toTypedArray()

    private val permissionRequest =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { _ ->
            // Only the missing permissions were asked, so read the real state.
            // Audio is required; a denied local-network permission surfaces as
            // a visible transport/NSD error rather than a silent no-start.
            val launch = pendingLaunch
            pendingLaunch = null
            val recordAudioGranted = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
            if (recordAudioGranted && launch != null) startService(launch)
            if (!recordAudioGranted && launch != null && launch !is FieldLaunchRequest.ChirpLab) {
                FieldSessionEntryBoard.publish(
                    SessionEntryState.Failed(SessionEntryFailure.PermissionDenied(SessionEntryPermission.MICROPHONE), launch.sessionTransport()),
                )
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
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
        if (savedInstanceState == null) {
            handleLaunchIntent(intent)
        } else {
            // A rotation while the permission dialog is up must not drop the launch: the result
            // arrives at this new instance, and the Start flow would otherwise sit in Preparing.
            pendingLaunch = savedInstanceState.getBundle(SAVED_PENDING_LAUNCH_EXTRAS_KEY)?.let { parseFieldLaunchRequest(it, appConfiguration) }
            launchAwaitingFocus = savedInstanceState.getBundle(SAVED_LAUNCH_AWAITING_FOCUS_EXTRAS_KEY)?.let { parseFieldLaunchRequest(it, appConfiguration) }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        pendingLaunch?.let { outState.putBundle(SAVED_PENDING_LAUNCH_EXTRAS_KEY, it.toExtras()) }
        launchAwaitingFocus?.let { outState.putBundle(SAVED_LAUNCH_AWAITING_FOCUS_EXTRAS_KEY, it.toExtras()) }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleLaunchIntent(intent)
    }

    private fun handleLaunchIntent(intent: Intent?) {
        val request = parseFieldLaunchRequest(intent?.extras, appConfiguration) ?: return
        // Script launches often hit a dozing phone, and a microphone FGS may
        // only start while we are really visible ("top sleeping" is refused):
        // show over the keyguard, wake the screen, start on window focus.
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        wakeScreenBriefly()
        launchAwaitingFocus = request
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
        // Unattended script launch: never park it behind an optional (location) dialog nobody will answer.
        startWhenPermitted(request, askForLocation = false)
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
        // startWhenPermitted, which asks for what the request needs and publishes PermissionDenied.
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

    private fun startWhenPermitted(request: FieldLaunchRequest) = startWhenPermitted(request, askForLocation = true)

    private fun startWhenPermitted(request: FieldLaunchRequest, askForLocation: Boolean) {
        val missing = requiredRuntimePermissions.filter { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }
        val recordAudioGranted = Manifest.permission.RECORD_AUDIO !in missing
        // Chirp lab has no use for location.
        val locationToAsk = if (!askForLocation || request is FieldLaunchRequest.ChirpLab) emptyList() else locationPermissionsToAsk()
        val motionToAsk = if (request is FieldLaunchRequest.ChirpLab) emptyList() else activityRecognitionToAsk()
        val optionalToAsk = locationToAsk + motionToAsk
        if (recordAudioGranted && optionalToAsk.isEmpty() && (missing.isEmpty() || request !is FieldLaunchRequest.Session)) {
            startService(request)
        } else {
            pendingLaunch = request
            if (locationToAsk.isNotEmpty()) locationPermissionRequested = true
            if (motionToAsk.isNotEmpty()) activityRecognitionRequested = true
            permissionRequest.launch((missing + optionalToAsk).toTypedArray())
        }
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

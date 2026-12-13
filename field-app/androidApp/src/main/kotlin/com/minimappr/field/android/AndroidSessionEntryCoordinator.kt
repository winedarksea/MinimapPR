package com.minimappr.field.android

import android.content.Context
import android.util.Log
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.node.FieldServiceStatusBoard
import com.minimappr.field.session.SessionLaunchParameters
import com.minimappr.field.session.SessionLaunchRole
import com.minimappr.field.session.checkRelayHealthOnAndroid
import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.FieldNetworkPreflightConfiguration
import com.minimappr.field.session.entry.FieldNetworkSnapshot
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.RelayHealthCheckOutcome
import com.minimappr.field.session.entry.RelayHealthState
import com.minimappr.field.session.entry.SessionEntryCoordinator
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.session.entry.reduceHostingReadiness
import com.minimappr.field.session.sessionLaunchParametersFromSettings
import com.minimappr.field.session.fieldSettingsSessionAuthority
import com.minimappr.field.session.runsASessionHere
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.settings.FieldUserSettingsStore
import com.minimappr.field.ui.settings.FieldSettingsSessionAuthority
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlin.coroutines.cancellation.CancellationException

private const val LOG_TAG = "FieldSessionEntry"

/** How long the pre-flight keeps running after the last Host card stops observing it (rotation, brief navigation). */
private const val HOSTING_READINESS_STOP_TIMEOUT_MILLISECONDS = 5_000L

/**
 * [SessionEntryCoordinator] for the Android shell. Requests become launch
 * parameters built from the saved settings and go to the foreground service
 * through [launchSession] (the activity's permission-checked start); the
 * service runs the session and reports progress on [FieldSessionEntryBoard].
 *
 * Effective relay URL = settings `device.relayUrl`. There is no build-time
 * default relay, so null means cellular hosting is blocked with
 * `RELAY_NOT_CONFIGURED` and a code join fails with `RelayNotConfigured`.
 */
class AndroidSessionEntryCoordinator(
    context: Context,
    private val configuration: FieldAppConfiguration,
    private val settingsStore: FieldUserSettingsStore,
    override val discoveredSessions: StateFlow<List<DiscoveredSession>>,
    private val launchSession: (FieldLaunchRequest) -> Unit,
    private val stopSession: () -> Unit,
    private val scope: CoroutineScope,
    preflightConfiguration: FieldNetworkPreflightConfiguration = FieldNetworkPreflightConfiguration(),
) : SessionEntryCoordinator {
    override val state: StateFlow<SessionEntryState> = FieldSessionEntryBoard.state

    private val preflightProbe = FieldNetworkPreflightProbe(context.applicationContext, preflightConfiguration, ::checkRelayHealth)

    override val hostingReadiness: StateFlow<HostingReadinessByChoice> = preflightProbe
        .hostingReadiness(settingsStore.settings.map { it.device.relayUrl }.distinctUntilChanged())
        .stateIn(
            scope,
            SharingStarted.WhileSubscribed(HOSTING_READINESS_STOP_TIMEOUT_MILLISECONDS),
            reduceHostingReadiness(FieldNetworkSnapshot.NONE, RelayHealthState.Checking),
        )

    /** Joined → the host's values (null until its settings arrive); hosting or solo → own, applying next session. */
    override val settingsAuthority: StateFlow<FieldSettingsSessionAuthority> = combine(
        FieldSessionEntryBoard.state.map { it is SessionEntryState.Joined }.distinctUntilChanged(),
        FieldServiceStatusBoard.status.map { it.session?.sessionSettings }.distinctUntilChanged(),
        FieldServiceStatusBoard.status.map { it.runsASessionHere() }.distinctUntilChanged(),
        ::fieldSettingsSessionAuthority,
    ).stateIn(scope, SharingStarted.Eagerly, FieldSettingsSessionAuthority.ThisPhone)

    override fun start(request: SessionEntryRequest) {
        val settings = settingsStore.settings.value
        val relayUrl = settings.device.relayUrl
        val transport = request.transport()
        if (transport == SessionTransportKind.CLOUD_RELAY && relayUrl == null) {
            FieldSessionEntryBoard.publish(SessionEntryState.Failed(SessionEntryFailure.RelayNotConfigured, transport))
            return
        }
        val launch = when (request) {
            SessionEntryRequest.Solo -> FieldLaunchRequest.Capture(
                sessionLaunchParametersFromSettings(settings, SessionLaunchRole.SOLO_CAPTURE, defaultRunId("capture")),
            )
            is SessionEntryRequest.Host -> FieldLaunchRequest.Session(
                sessionLaunchParametersFromSettings(settings, SessionLaunchRole.HOST, sessionRunId(SessionLaunchRole.HOST), request.choice.transport),
            )
            is SessionEntryRequest.Join -> FieldLaunchRequest.Session(joinParameters(request.target, settings))
        }
        FieldSessionEntryBoard.publish(SessionEntryState.Preparing(SessionEntryPreparationStep.REQUESTING_PERMISSIONS, transport))
        launchSession(launch)
    }

    override fun cancel() {
        stopSession()
        FieldSessionEntryBoard.publish(SessionEntryState.Idle)
    }

    override fun reissueJoinCode() {
        val reissue = FieldSessionEntryBoard.joinCodeReissuer ?: return
        scope.launch {
            try {
                reissue()
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                // The old code stays shown and valid; the user can tap again.
                Log.w(LOG_TAG, "join code reissue failed: $failure")
            }
        }
    }

    private fun joinParameters(target: JoinTarget, settings: FieldUserSettings): SessionLaunchParameters {
        val runId = sessionRunId(SessionLaunchRole.JOIN)
        return when (target) {
            is JoinTarget.Discovered -> sessionLaunchParametersFromSettings(
                settings, SessionLaunchRole.JOIN, runId, hostAddress = target.hostAndPort, expectedSessionIdHex = target.sessionIdHex,
            )
            is JoinTarget.Address -> sessionLaunchParametersFromSettings(settings, SessionLaunchRole.JOIN, runId, hostAddress = target.hostAndPort.trim())
            is JoinTarget.Code -> sessionLaunchParametersFromSettings(
                settings, SessionLaunchRole.JOIN, runId, transport = SessionTransportKind.CLOUD_RELAY, typedJoinCode = target.typedJoinCode,
            )
        }
    }

    private fun sessionRunId(role: SessionLaunchRole) = defaultRunId("session-${role.wireName}")

    private suspend fun checkRelayHealth(relayUrl: String): RelayHealthCheckOutcome =
        checkRelayHealthOnAndroid(relayUrl, configuration.session)
}

private fun SessionEntryRequest.transport(): SessionTransportKind? = when (this) {
    SessionEntryRequest.Solo -> null
    is SessionEntryRequest.Host -> choice.transport
    is SessionEntryRequest.Join -> target.transport
}

package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.permissions.FieldPermissionFeatureUse
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.session.chainJsonForSoundCategories
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.FieldPlatformBackHandler
import com.minimappr.field.ui.FieldScreen
import com.minimappr.field.ui.heard.HeardSessionScreen
import com.minimappr.field.ui.live.LiveInviteCardState
import com.minimappr.field.ui.live.LiveScreen
import com.minimappr.field.ui.live.headlineSoundCategories
import com.minimappr.field.ui.permissions.FieldEntryPermissionScreen
import com.minimappr.field.ui.permissions.FieldNearbySessionsPermission
import com.minimappr.field.ui.permissions.FieldOptionalPermissionOffer
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/** Everything the services-driven app needs besides [FieldAppServices]. */
class FieldServicesAppInputs(
    val serviceStatus: FieldServiceStatus,
    val ffiSurfaceVersion: Long,
    /** Raw NSD hosts, only for the legacy Session developer tab. */
    val discoveredHosts: List<DiscoveredFieldHost>,
    val actions: FieldAppActions,
    val liveViewConfiguration: FieldLiveViewConfiguration,
    val platformBackHandler: FieldPlatformBackHandler,
    val configuration: StartFlowConfiguration = StartFlowConfiguration(),
)

/**
 * The app once the shell provides [FieldAppServices]: Start / Join / Host /
 * Settings / Developer tools by route, Preparing / Failed / Live / Heard this
 * session by session state ([resolveFieldAppScreen]). The route stack lives in saved state.
 */
@Composable
fun FieldServicesApp(services: FieldAppServices, inputs: FieldServicesAppInputs) {
    val sessionEntry = services.sessionEntry
    val entryState by sessionEntry.state.collectAsState()
    val settings by services.settingsStore.settings.collectAsState()
    var savedRouteStack by rememberSaveable { mutableStateOf(FieldAppRouteStack().toSavedState()) }
    val routeStack = FieldAppRouteStack.fromSavedState(savedRouteStack)
    val navigateTo: (FieldAppRouteStack) -> Unit = { savedRouteStack = it.toSavedState() }
    val push: (FieldAppRoute) -> Unit = { route -> navigateTo(FieldAppRouteStack.fromSavedState(savedRouteStack).push(route)) }
    val pop: () -> Unit = { FieldAppRouteStack.fromSavedState(savedRouteStack).pop()?.let(navigateTo) }
    var lastRequest by rememberSaveable(stateSaver = RepeatableEntryRequestSaver) { mutableStateOf<SessionEntryRequest?>(null) }
    val startRequest: (SessionEntryRequest) -> Unit = { request ->
        inputs.actions.onEnsurePermissionsForSessionEntry(request) {
            lastRequest = request
            sessionEntry.start(request)
        }
    }

    val permissionState by services.permissions.state.collectAsState()
    var joinDraft by rememberSaveable(stateSaver = JoinEntryDraft.Saver) { mutableStateOf(JoinEntryDraft()) }

    val unreadHeardSession by services.heardSessions.unread.collectAsState()
    val screen = resolveFieldAppScreen(routeStack, entryState, inputs.serviceStatus, unreadHeardSession)
    val currentRouteStack by rememberUpdatedState(routeStack)
    // A cancelled join is Idle a moment before its service has stopped: Join and what was typed there must stay.
    val isStoppingSession = entryState == SessionEntryState.Idle && inputs.serviceStatus.mode == FieldServiceMode.SESSION
    val runHasBegun = screen == FieldAppScreen.Live && !isStoppingSession
    LaunchedEffect(runHasBegun) {
        if (runHasBegun) {
            navigateTo(currentRouteStack.afterRunStarted())
            joinDraft = JoinEntryDraft()
        }
    }
    val entryPrompt = permissionState.entryPrompt
    if (entryPrompt != null) {
        // The waiting start decides what shows, over any route: it was just asked for.
        val abandonEntry = {
            services.permissions.cancelEntry()
            if (entryState is SessionEntryState.Preparing || entryState is SessionEntryState.Failed) sessionEntry.cancel()
        }
        inputs.platformBackHandler(true, abandonEntry)
        FieldEntryPermissionScreen(
            entryPrompt,
            permissionState.standingOf(entryPrompt),
            onAsk = services.permissions::confirmEntryPrompt,
            onOpenSystemSettings = { services.permissions.openSystemSettings(entryPrompt) },
            onBack = abandonEntry,
        )
        return
    }
    val backAction = fieldAppBackAction(screen, routeStack)
    // Settings saves what was typed before it leaves, so it handles Back itself.
    val screenHandlesBack = screen is FieldAppScreen.Route && screen.route == FieldAppRoute.SETTINGS
    if (!screenHandlesBack) inputs.platformBackHandler(backAction != FieldAppBackAction.NotHandled) {
        when (backAction) {
            is FieldAppBackAction.PopRoute -> navigateTo(backAction.remaining)
            FieldAppBackAction.CancelSessionEntry -> sessionEntry.cancel()
            FieldAppBackAction.DismissHeardSession -> services.heardSessions.dismiss()
            FieldAppBackAction.NotHandled -> Unit
        }
    }

    when (screen) {
        is FieldAppScreen.Preparing -> SessionEntryPreparingScreen(screen.step, screen.transport, onCancel = sessionEntry::cancel)
        is FieldAppScreen.Failed -> SessionEntryFailedScreen(
            reason = screen.reason,
            onRetry = lastRequest?.takeIf { screen.reason.retryingSameRequestCanHelp }
                ?.withCodeFrom(joinDraft, JoinCodeInputFormatter(inputs.configuration))
                ?.let { request -> { startRequest(request) } },
            onBack = sessionEntry::cancel,
        )
        FieldAppScreen.Live -> FieldServicesLive(
            services,
            inputs,
            entryState.liveInviteCard(advertisedPhoneName = settings.device.phoneName),
            onOpenSettings = { push(FieldAppRoute.SETTINGS) },
        )
        is FieldAppScreen.HeardThisSession -> HeardSessionScreen(screen.heard, services.clockText, onBack = services.heardSessions::dismiss)
        FieldAppScreen.ChirpLabRun -> FieldDeveloperToolsDestination(inputs, FieldScreen.CHIRP_LAB, onBack = null)
        is FieldAppScreen.Route -> when (screen.route) {
            FieldAppRoute.START -> FieldStartDestination(services, inputs.configuration, push, startRequest)
            FieldAppRoute.JOIN -> {
                val discovered by sessionEntry.discoveredSessions.collectAsState()
                val readiness by sessionEntry.hostingReadiness.collectAsState()
                JoinScreen(
                    joinSessionRows(discovered),
                    onJoin = { startRequest(SessionEntryRequest.Join(it)) },
                    onBack = pop,
                    configuration = inputs.configuration,
                    draft = joinDraft,
                    onDraftChange = { joinDraft = it },
                    cellularAvailability = cellularJoinAvailability(settings.device.relayUrl, readiness.cellular),
                    onSetUpRelay = { push(FieldAppRoute.RELAY_SETUP) },
                    nearbySessionsPermission = { FieldNearbySessionsPermission(services.permissions) },
                )
            }
            FieldAppRoute.HOST -> {
                val readiness by sessionEntry.hostingReadiness.collectAsState()
                HostScreen(hostChoiceCards(readiness), onHost = { startRequest(SessionEntryRequest.Host(it)) }, onBack = pop, onSetUpRelay = { push(FieldAppRoute.RELAY_SETUP) })
            }
            FieldAppRoute.RELAY_SETUP -> RelaySetupDestination(
                services.settingsStore,
                // Two taps can both arrive before the screen is gone; the second must not leave Join or Host too.
                onDone = { if (FieldAppRouteStack.fromSavedState(savedRouteStack).top == FieldAppRoute.RELAY_SETUP) pop() },
            )
            FieldAppRoute.SETTINGS -> FieldSettingsDestination(
                services,
                inputs.platformBackHandler,
                onBack = pop,
                onOpenChirpLab = { push(FieldAppRoute.DEVELOPER_CHIRP_LAB) },
                onOpenSyncStatus = { push(FieldAppRoute.DEVELOPER_SYNC_STATUS) },
            )
            FieldAppRoute.SOUND_CHOICE -> SoundChoiceDestination(services, onBack = pop)
            FieldAppRoute.DEVELOPER_CHIRP_LAB -> FieldDeveloperToolsDestination(inputs, FieldScreen.CHIRP_LAB, onBack = pop)
            FieldAppRoute.DEVELOPER_SYNC_STATUS -> FieldDeveloperToolsDestination(inputs, FieldScreen.SESSION, onBack = pop)
        }
    }
}

@Composable
private fun FieldStartDestination(
    services: FieldAppServices,
    configuration: StartFlowConfiguration,
    push: (FieldAppRoute) -> Unit,
    startRequest: (SessionEntryRequest) -> Unit,
) {
    val settings by services.settingsStore.settings.collectAsState()
    val modelMembers by services.modelStore.members.collectAsState()
    val chainJson = settings.session.classifierChainJson
    val categories = settings.session.reportableSoundCategories
    // The members the selected categories run, as the launch will (an older saved chain may have them off).
    val chain = remember(chainJson, categories, services.classifierChainEditor) {
        // An unreadable chain cannot be edited: parsing it as saved reports it as unreadable.
        val runningChainJson = try {
            chainJsonForSoundCategories(chainJson, categories)
        } catch (unreadable: FieldFfiException) {
            chainJson
        }
        services.classifierChainEditor.parseMembers(runningChainJson)
    }
    StartScreen(
        banner = selectStartBanner(chain, modelMembers, configuration),
        listenChoice = startListenChoice(chain, modelMembers, categories),
        callbacks = StartScreenCallbacks(
            onOpenJoin = { push(FieldAppRoute.JOIN) },
            onOpenHost = { push(FieldAppRoute.HOST) },
            onChooseSounds = { push(FieldAppRoute.SOUND_CHOICE) },
            onListenSolo = { startRequest(SessionEntryRequest.Solo) },
            onOpenSettings = { push(FieldAppRoute.SETTINGS) },
            onBannerAction = { action ->
                when (action) {
                    is StartBannerAction.DownloadModel -> services.modelStore.startDownload(action.memberId)
                    StartBannerAction.OpenSettings -> push(FieldAppRoute.SETTINGS)
                }
            },
        ),
    )
}

/** Live, with Stop ending the session entry too (cancel is idempotent; the service stop covers script launches). */
@Composable
private fun FieldServicesLive(
    services: FieldAppServices,
    inputs: FieldServicesAppInputs,
    inviteCard: LiveInviteCardState?,
    onOpenSettings: () -> Unit,
) {
    val sessionEntry = services.sessionEntry
    val settings by services.settingsStore.settings.collectAsState()
    val liveActions = remember(inputs.actions, sessionEntry) {
        inputs.actions.withStopService {
            sessionEntry.cancel()
            inputs.actions.onStopService()
        }
    }
    Surface(modifier = Modifier.fillMaxSize().testTag(StartFlowTestTags.LIVE_CONTAINER)) {
        LiveScreen(
            modifier = Modifier.fieldScreenInsetsPadding(),
            serviceStatus = inputs.serviceStatus,
            configuration = inputs.liveViewConfiguration,
            actions = liveActions,
            inviteCard = inviteCard,
            onRequestNewJoinCode = sessionEntry::reissueJoinCode,
            onOpenSettings = onOpenSettings,
            optionalPermissionOffer = {
                FieldOptionalPermissionOffer(
                    services.permissions,
                    FieldPermissionFeatureUse(
                        listening = inputs.serviceStatus.serviceState == FieldCaptureServiceState.RUNNING,
                        withOtherPhones = inputs.serviceStatus.mode == FieldServiceMode.SESSION,
                        flagsUnusualBirds = settings.device.flagRegionallyUnusualSpecies,
                    ),
                    reportedSounds = inputs.serviceStatus.headlineSoundCategories(),
                )
            },
        )
    }
}

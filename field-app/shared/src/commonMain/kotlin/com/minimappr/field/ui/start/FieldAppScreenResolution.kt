package com.minimappr.field.ui.start

import com.minimappr.field.heard.HeardSession
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind

/** What the app shows right now: a navigated route or a session-driven screen. */
sealed interface FieldAppScreen {
    data class Route(val route: FieldAppRoute) : FieldAppScreen

    data class Preparing(val step: SessionEntryPreparationStep, val transport: SessionTransportKind?) : FieldAppScreen

    data class Failed(val reason: SessionEntryFailure) : FieldAppScreen

    /** A session (hosting / joined) or a solo listen is up. */
    data object Live : FieldAppScreen

    /** A run ended and its list is still to be read. */
    data class HeardThisSession(val heard: HeardSession) : FieldAppScreen

    /** A chirp-lab run (script launch or Developer tools) has no live picture; show its developer screen. */
    data object ChirpLabRun : FieldAppScreen
}

/** The service is running something the Live screen draws (SESSION, or CAPTURE = Listen solo). */
fun FieldServiceStatus.runShowsLiveScreen(): Boolean =
    (serviceState == FieldCaptureServiceState.STARTING || serviceState == FieldCaptureServiceState.RUNNING) &&
        (mode == FieldServiceMode.SESSION || mode == FieldServiceMode.CAPTURE)

fun FieldServiceStatus.chirpLabRunActive(): Boolean =
    mode == FieldServiceMode.CHIRP_LAB &&
        (serviceState == FieldCaptureServiceState.STARTING || serviceState == FieldCaptureServiceState.RUNNING)

private val FieldAppRoute.overlaysSessionScreens: Boolean
    get() = this == FieldAppRoute.SETTINGS ||
        this == FieldAppRoute.DEVELOPER_CHIRP_LAB ||
        this == FieldAppRoute.DEVELOPER_SYNC_STATUS

/**
 * Settings and developer routes stay on top of everything (a run keeps
 * going underneath). Otherwise the session entry state wins over the
 * Start / Join / Host routes, and a running service (including a script
 * `am start` launch the coordinator never saw) shows Live. The list of a
 * finished run ([unreadHeardSession]) comes before Start, however it was stopped.
 */
fun resolveFieldAppScreen(
    routeStack: FieldAppRouteStack,
    entryState: SessionEntryState,
    serviceStatus: FieldServiceStatus,
    unreadHeardSession: HeardSession? = null,
): FieldAppScreen {
    val top = routeStack.top
    if (top.overlaysSessionScreens) return FieldAppScreen.Route(top)
    return when (entryState) {
        is SessionEntryState.Preparing -> FieldAppScreen.Preparing(entryState.step, entryState.transport)
        is SessionEntryState.Failed -> FieldAppScreen.Failed(entryState.reason)
        is SessionEntryState.HostingWifi, is SessionEntryState.HostingCellular, is SessionEntryState.Joined -> FieldAppScreen.Live
        SessionEntryState.Idle -> when {
            serviceStatus.runShowsLiveScreen() -> FieldAppScreen.Live
            serviceStatus.chirpLabRunActive() -> FieldAppScreen.ChirpLabRun
            unreadHeardSession != null -> FieldAppScreen.HeardThisSession(unreadHeardSession)
            else -> FieldAppScreen.Route(top)
        }
    }
}

/** What a system back press does on [screen]. */
sealed interface FieldAppBackAction {
    data class PopRoute(val remaining: FieldAppRouteStack) : FieldAppBackAction

    /** Preparing: abandon the start. Failed: dismiss back to the choice that failed. Both are `SessionEntryActions.cancel()`. */
    data object CancelSessionEntry : FieldAppBackAction

    /** The list was read: the same as its Done. */
    data object DismissHeardSession : FieldAppBackAction

    /** Live, a chirp-lab run and the Start root: the platform handles it (leaving the app keeps a run going in its service). */
    data object NotHandled : FieldAppBackAction
}

fun fieldAppBackAction(screen: FieldAppScreen, routeStack: FieldAppRouteStack): FieldAppBackAction = when (screen) {
    is FieldAppScreen.Preparing, is FieldAppScreen.Failed -> FieldAppBackAction.CancelSessionEntry
    is FieldAppScreen.HeardThisSession -> FieldAppBackAction.DismissHeardSession
    FieldAppScreen.Live, FieldAppScreen.ChirpLabRun -> FieldAppBackAction.NotHandled
    is FieldAppScreen.Route -> routeStack.pop()?.let { FieldAppBackAction.PopRoute(it) } ?: FieldAppBackAction.NotHandled
}

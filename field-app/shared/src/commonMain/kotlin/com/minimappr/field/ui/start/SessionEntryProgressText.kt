package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.ui.WI_FI

/** Plain words for what preparation is doing, so the screen shows progress instead of a bare spinner. */
fun SessionEntryPreparationStep.progressText(): String = when (this) {
    SessionEntryPreparationStep.REQUESTING_PERMISSIONS -> "Waiting for permissions…"
    SessionEntryPreparationStep.CHECKING_NETWORK -> "Checking the network…"
    SessionEntryPreparationStep.OPENING_LOCAL_SERVER -> "Opening the session on this $WI_FI…"
    SessionEntryPreparationStep.REGISTERING_WITH_RELAY -> "Registering with the session relay…"
    SessionEntryPreparationStep.ISSUING_JOIN_CODE -> "Getting a join code…"
    SessionEntryPreparationStep.SEARCHING_FOR_HOST -> "Looking for the host…"
    SessionEntryPreparationStep.RESOLVING_JOIN_CODE -> "Looking up the code…"
    SessionEntryPreparationStep.EXCHANGING_JOIN_CODE_KEYS -> "Checking the code with the host…"
    SessionEntryPreparationStep.CONNECTING_TO_HOST -> "Connecting to the host…"
    SessionEntryPreparationStep.STARTING_AUDIO -> "Starting the microphone…"
}

/** Title over the progress line; the transport when known ("Starting a Wi-Fi session"). */
fun preparingTitle(transport: SessionTransportKind?): String = when (transport) {
    SessionTransportKind.LOCAL_WIFI -> "Starting a $WI_FI session"
    SessionTransportKind.CLOUD_RELAY -> "Starting a cellular session"
    null -> "Starting"
}

const val SESSION_ENTRY_FAILED_TITLE = "Couldn't start"

/**
 * Whether "Try again" with the same request can succeed: true for
 * conditions that change on their own (network, relay, host reachability,
 * audio), false when the user must change something first (the code, a
 * setting, a permission in system settings, the app version).
 */
val SessionEntryFailure.retryingSameRequestCanHelp: Boolean
    get() = when (this) {
        is SessionEntryFailure.RelayUnreachable,
        SessionEntryFailure.NoInternetConnection,
        SessionEntryFailure.NoWifiNetwork,
        SessionEntryFailure.NoHostFound,
        is SessionEntryFailure.HostUnreachable,
        is SessionEntryFailure.NoHostAtAddress,
        SessionEntryFailure.RelayHostGaveNoAnswer,
        is SessionEntryFailure.AudioStartFailed,
        is SessionEntryFailure.Unexpected,
        -> true
        is SessionEntryFailure.WrongJoinCode,
        SessionEntryFailure.JoinCodeMalformed,
        SessionEntryFailure.JoinCodeExpired,
        SessionEntryFailure.JoinCodeExhausted,
        SessionEntryFailure.RelayNotConfigured,
        SessionEntryFailure.NeedsAppUpdate,
        SessionEntryFailure.HostEndedSession,
        is SessionEntryFailure.PermissionDenied,
        -> false
    }

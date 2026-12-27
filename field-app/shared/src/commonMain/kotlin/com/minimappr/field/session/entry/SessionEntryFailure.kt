package com.minimappr.field.session.entry

import com.minimappr.field.ui.WI_FI

/** A runtime permission a session choice needs. */
enum class SessionEntryPermission(val wireName: String) {
    MICROPHONE("microphone"),
    NOTIFICATIONS("notifications"),
    LOCAL_NETWORK("local_network"),
    NEARBY_WIFI_DEVICES("nearby_wifi_devices"),
}

/**
 * Why entering a session failed. `wireName` is the SESSION_ENTRY
 * `failure_reason`; `userFacingExplanation` is the sentence the Start flow
 * shows (what happened and what to do).
 */
sealed interface SessionEntryFailure {
    val wireName: String
    val userFacingExplanation: String

    /** The relay resolved the code but the secret digits were wrong. `remainingAttempts` is null when the relay does not say. */
    data class WrongJoinCode(val remainingAttempts: Int?) : SessionEntryFailure {
        override val wireName get() = "wrong_join_code"
        override val userFacingExplanation get() =
            "That code didn't match. Check it with the host and try again." +
                (remainingAttempts?.let { " $it tries left." } ?: "")
    }

    data object JoinCodeMalformed : SessionEntryFailure {
        override val wireName = "join_code_malformed"
        override val userFacingExplanation = "A code is four letters, a dash and six digits, like K7QX-731904."
    }

    /** The relay no longer knows the code (expired, replaced or never issued; the relay cannot tell these apart). */
    data object JoinCodeExpired : SessionEntryFailure {
        override val wireName = "join_code_expired"
        override val userFacingExplanation = "This code has expired. Ask the host for a new code."
    }

    /** Too many wrong attempts against this code; the host must issue a new one. */
    data object JoinCodeExhausted : SessionEntryFailure {
        override val wireName = "join_code_exhausted"
        override val userFacingExplanation = "Too many wrong tries for this code. Ask the host to tap New code."
    }

    data object RelayNotConfigured : SessionEntryFailure {
        override val wireName = "relay_not_configured"
        override val userFacingExplanation = "No relay address is set. Add one in Settings to use cellular sessions."
    }

    data class RelayUnreachable(val detail: String?) : SessionEntryFailure {
        override val wireName get() = "relay_unreachable"
        override val userFacingExplanation get() = "Couldn't reach the session relay. Check your mobile data and try again."
    }

    data object NoInternetConnection : SessionEntryFailure {
        override val wireName = "no_internet_connection"
        override val userFacingExplanation = "This phone has no internet connection. Turn on mobile data or join a $WI_FI network."
    }

    data object NoWifiNetwork : SessionEntryFailure {
        override val wireName = "no_wifi_network"
        override val userFacingExplanation = "Join a $WI_FI network or turn on a hotspot first."
    }

    /** Join without an address: no host answered NSD in time. */
    data object NoHostFound : SessionEntryFailure {
        override val wireName = "no_host_found"
        override val userFacingExplanation = "No session found on this $WI_FI. Make sure the host has started one on the same network."
    }

    /** Join: nothing at the address accepted a connection in time. Somebody who picked a found session never saw its address. */
    data class NoHostAtAddress(val hostAndPort: String, val addressWasTyped: Boolean) : SessionEntryFailure {
        override val wireName get() = "no_host_at_address"
        override val userFacingExplanation get() = if (addressWasTyped) {
            "No host answers at $hostAndPort. Check the address, that the host is still hosting, and that both phones are on the same $WI_FI or hotspot."
        } else {
            "The host of this session doesn't answer. Check that it is still hosting, and that both phones are on the same $WI_FI or hotspot."
        }
    }

    data class HostUnreachable(val detail: String?) : SessionEntryFailure {
        override val wireName get() = "host_unreachable"
        override val userFacingExplanation get() = "Couldn't connect to the host. Check you're both on the same $WI_FI or hotspot."
    }

    /** Join by code: the host accepted the code, then never took this phone into the session. */
    data object RelayHostGaveNoAnswer : SessionEntryFailure {
        override val wireName = "relay_host_gave_no_answer"
        override val userFacingExplanation =
            "The code is right, but the host doesn't answer. If the host uses the web page, this app can't join it yet: host from the app on one of the phones."
    }

    /** The host runs another wire protocol and refuses the join. */
    data object NeedsAppUpdate : SessionEntryFailure {
        override val wireName = "needs_app_update"
        override val userFacingExplanation = "The host is running a different version of the app. Update both phones to the same version."
    }

    data object HostEndedSession : SessionEntryFailure {
        override val wireName = "host_ended_session"
        override val userFacingExplanation = "The host ended the session."
    }

    data class PermissionDenied(val permission: SessionEntryPermission) : SessionEntryFailure {
        override val wireName get() = "permission_denied"
        override val userFacingExplanation get() = when (permission) {
            SessionEntryPermission.MICROPHONE -> "The microphone permission is needed to listen. Allow it in system settings."
            SessionEntryPermission.NOTIFICATIONS -> "The notification permission is needed to keep listening in the background."
            SessionEntryPermission.LOCAL_NETWORK, SessionEntryPermission.NEARBY_WIFI_DEVICES ->
                "The local network permission is needed to find and reach other phones on this $WI_FI."
        }
    }

    data class AudioStartFailed(val detail: String?) : SessionEntryFailure {
        override val wireName get() = "audio_start_failed"
        override val userFacingExplanation get() = "The microphone or speaker couldn't start. Close other apps using audio and try again."
    }

    /** Anything not classified above; `detail` carries the exception text for logs and bench output. */
    data class Unexpected(val detail: String) : SessionEntryFailure {
        override val wireName get() = "unexpected"
        override val userFacingExplanation get() = "Something went wrong starting the session: $detail"
    }
}

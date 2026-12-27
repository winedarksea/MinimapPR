package com.minimappr.field.transport

/** Joiner progress through the SPAKE2 join-code exchange. Hosts stay [NOT_APPLICABLE]. */
enum class RelayJoinerAdmission { NOT_APPLICABLE, AWAITING_HOST, EXCHANGING, ACCEPTED, REJECTED }

/**
 * Live view of one relay link for the session runner, status panel and the
 * `SESSION_ENTRY` dumpsys line. Derived from `FieldRelayLinkEvent`s, so it
 * never needs the link mutex to read.
 */
data class RelayTransportState(
    val isHost: Boolean,
    /** The relay welcomed the current socket. */
    val socketWelcomed: Boolean = false,
    /** Mirrors `LinkReadyChanged`; what the device gets as link up/down. */
    val linkReady: Boolean = false,
    /** Joiner: a host socket is bound in the relay session. */
    val hostPresent: Boolean = false,
    /** Peers announced by the relay since this socket's welcome (other than us). */
    val connectedPeerIds: Set<UInt> = emptySet(),
    /** Host: peers that have the web page open. Kept when one drops: its peer id stays its own. */
    val browserPeerIds: Set<UInt> = emptySet(),
    val joinerAdmission: RelayJoinerAdmission =
        if (isHost) RelayJoinerAdmission.NOT_APPLICABLE else RelayJoinerAdmission.AWAITING_HOST,
    val reconnectAttempts: Long = 0,
    /** The relay refused the session for a usage cap; it stays refused for the session. */
    val relaySessionCapReached: Boolean = false,
    /** Last socket/upgrade error or relay frame rejection, for diagnostics. */
    val lastError: String? = null,
) {
    val connectedBrowserCount: Int get() = connectedPeerIds.count { it in browserPeerIds }

    /** Peers that run the app. */
    val connectedPhoneCount: Int get() = connectedPeerIds.size - connectedBrowserCount
}

/** What the host shows for its current join code (plan appendix `HostJoinCodeDisplay`). */
data class RelayHostJoinCodeDisplay(
    val displayText: String,
    val lookupCode: String,
    val expiresAtUnixMilliseconds: Long,
    val failedAttempts: Int,
    val maximumFailedAttempts: Int,
    /** Too many wrong attempts: the code no longer admits anyone; offer "new code". */
    val exhausted: Boolean = false,
)

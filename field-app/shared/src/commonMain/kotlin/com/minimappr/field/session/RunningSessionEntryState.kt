package com.minimappr.field.session

import com.minimappr.field.session.entry.HostJoinCodeDisplay
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind

/** Thrown by the session runner when entry fails for a reason the Start flow can name. */
class SessionEntryFailedException(val failure: SessionEntryFailure, cause: Throwable? = null) :
    Exception("${failure.wireName}: ${failure.userFacingExplanation}", cause)

/** A relay host's join code and socket, as the entry state needs them. */
data class RelayHostEntryFacts(val joinCode: HostJoinCodeDisplay?, val relayConnected: Boolean)

/**
 * The entry state of a session whose controller is running, derived from
 * its live status (and, for a relay host, its join code). Solo has no
 * session entry, so it reads as [SessionEntryState.Idle].
 *
 * Member count is the host's picture (`nodes`, itself included): what the
 * mesh admitted, not merely who holds a socket.
 */
fun runningSessionEntryState(
    role: SessionLaunchRole,
    transport: SessionTransportKind,
    status: FieldSessionStatus,
    lanJoinAddresses: List<String>,
    relayHost: RelayHostEntryFacts?,
): SessionEntryState {
    val memberCount = status.picture?.nodes?.size?.coerceAtLeast(1) ?: 1
    return when (role) {
        SessionLaunchRole.SOLO_CAPTURE -> SessionEntryState.Idle
        SessionLaunchRole.HOST -> when (transport) {
            SessionTransportKind.LOCAL_WIFI -> SessionEntryState.HostingWifi(lanJoinAddresses, memberCount)
            SessionTransportKind.CLOUD_RELAY -> {
                val joinCode = relayHost?.joinCode
                if (joinCode == null) {
                    SessionEntryState.Preparing(SessionEntryPreparationStep.ISSUING_JOIN_CODE, transport)
                } else {
                    SessionEntryState.HostingCellular(joinCode, memberCount, relayHost.relayConnected)
                }
            }
        }
        SessionLaunchRole.JOIN -> if (status.sync?.joined == true) {
            SessionEntryState.Joined(transport, hostDisplayName(status))
        } else {
            SessionEntryState.Preparing(SessionEntryPreparationStep.CONNECTING_TO_HOST, transport)
        }
    }
}

private fun hostDisplayName(status: FieldSessionStatus): String? {
    val picture = status.picture ?: return null
    val hostNode = picture.nodes.firstOrNull { it.nodeId == picture.hostNodeId } ?: return null
    return hostNode.displayName?.takeIf { it.isNotBlank() } ?: hostNode.platformName
}

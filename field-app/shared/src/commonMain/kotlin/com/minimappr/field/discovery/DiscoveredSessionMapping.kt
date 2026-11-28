package com.minimappr.field.discovery

import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionCompatibility

/**
 * The host's join gate refuses any peer on another wire protocol minor
 * (`peer_runs_same_protocol_minor`), so a mismatch on either number means
 * "needs app update". No TXT version (an older build) is UNKNOWN.
 */
fun sessionCompatibility(hostWireProtocolVersion: FieldWireProtocolVersion?, localWireProtocolVersion: FieldWireProtocolVersion): SessionCompatibility =
    when (hostWireProtocolVersion) {
        null -> SessionCompatibility.UNKNOWN
        localWireProtocolVersion -> SessionCompatibility.COMPATIBLE
        else -> SessionCompatibility.HOST_RUNS_OTHER_APP_BUILD
    }

/** Session id when advertised (stable across NSD renames), else the service name. */
fun DiscoveredFieldHost.toDiscoveredSession(localWireProtocolVersion: FieldWireProtocolVersion): DiscoveredSession =
    DiscoveredSession(
        stableId = sessionIdHex ?: serviceName,
        // The service name is what the host itself registered, so it is a real label when TXT has no name.
        hostDisplayName = hostDisplayName ?: serviceName,
        memberCount = memberCount,
        compatibility = sessionCompatibility(wireProtocolVersion, localWireProtocolVersion),
        joinTarget = JoinTarget.Discovered(hostAddress, port, sessionIdHex),
    )

/** Join list order: joinable first, then by name. */
fun discoveredSessionsFrom(hosts: List<DiscoveredFieldHost>, localWireProtocolVersion: FieldWireProtocolVersion): List<DiscoveredSession> =
    hosts.map { it.toDiscoveredSession(localWireProtocolVersion) }
        .distinctBy { it.stableId }
        .sortedWith(compareBy<DiscoveredSession> { !it.canJoin }.thenBy { it.hostDisplayName.lowercase() })

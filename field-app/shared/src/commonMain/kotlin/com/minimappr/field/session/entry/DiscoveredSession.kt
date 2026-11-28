package com.minimappr.field.session.entry

/** Whether a discovered host can be joined by this build. */
enum class SessionCompatibility {
    COMPATIBLE,

    /** The host's wire protocol differs: the host refuses the join, so the Join list greys it out ("needs app update"). */
    HOST_RUNS_OTHER_APP_BUILD,

    /** The host's TXT record carries no protocol version (an older build). Joinable; the join gate decides. */
    UNKNOWN,
}

/**
 * One row of the Join list. Only Wi-Fi (NSD) sessions exist here: cloud
 * sessions are never advertised, which is why `joinTarget` is the
 * LAN-only [JoinTarget.Discovered].
 */
data class DiscoveredSession(
    val stableId: String,
    val hostDisplayName: String,
    /** Phones in the session, host included; null when the host's TXT record does not say. */
    val memberCount: Int?,
    val compatibility: SessionCompatibility,
    val joinTarget: JoinTarget.Discovered,
) {
    val canJoin: Boolean get() = compatibility != SessionCompatibility.HOST_RUNS_OTHER_APP_BUILD
}

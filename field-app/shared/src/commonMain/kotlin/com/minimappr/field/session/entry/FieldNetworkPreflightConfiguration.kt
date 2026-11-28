package com.minimappr.field.session.entry

/** Network pre-flight timings (Host cards). */
data class FieldNetworkPreflightConfiguration(
    /**
     * Hotspot on/off fires no NetworkCallback (the AP is not a Network), so
     * the interface list is rescanned at this cadence while the flow is collected.
     */
    val localInterfaceRescanIntervalMilliseconds: Long = 3_000,
    /** A healthy relay is re-checked this often so a relay that went away flips the card back. */
    val relayHealthRecheckIntervalMilliseconds: Long = 30_000,
    /** After a failed check, retry sooner: a relay that just came up should make the card Ready quickly. */
    val relayHealthRetryAfterFailureMilliseconds: Long = 5_000,
    /** One health check may not take longer than this; longer counts as unreachable. */
    val relayHealthCheckTimeoutMilliseconds: Long = 5_000,
)

package com.minimappr.field.transport

/**
 * Shell-side knobs of the cloud relay transport. The link's own knobs
 * (chunk size, backoff, join-code attempts) live in Rust
 * (`FieldRelayLinkTuning`, `defaultFieldRelayLinkTuning()`); these only
 * pace the Kotlin socket loop and the entry flow.
 */
data class RelayTransportConfiguration(
    /**
     * The writer re-polls `pollTransmit` at least this often with no new
     * input, so time-driven link work (abandoning late chunks, scheduled
     * key-exchange flights) still moves on a quiet socket.
     */
    val transmitIdleWakeIntervalMilliseconds: Long = 250,
    /** While disconnected, how often `reconnectDue` is asked (the link owns the backoff). */
    val reconnectDuePollIntervalMilliseconds: Long = 100,
    /**
     * A joiner waits this long after connecting for the host to answer the
     * code exchange. Covers a host that is reconnecting; a wrong code fails
     * far sooner (one round trip).
     */
    val joinerAdmissionTimeoutMilliseconds: Long = 30_000,
    /** Relay HTTP calls (create, issue, resolve, health) give up after this. */
    val httpRequestTimeoutMilliseconds: Long = 10_000,
    /** Non-envelope link events kept for slow collectors (oldest dropped). */
    val linkEventBufferCapacity: Int = 64,
)

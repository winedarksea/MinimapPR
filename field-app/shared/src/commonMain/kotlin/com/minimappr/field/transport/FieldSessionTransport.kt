package com.minimappr.field.transport

/** Callbacks from a session transport; may arrive on any thread. */
interface FieldSessionTransportListener {
    fun onEnvelopeReceived(envelope: ByteArray)

    /** Joiner: the link to the host came up or went down. Hosts never call it. */
    fun onLinkStateChanged(linkUp: Boolean)
}

/**
 * Counters for the status panel and dumpsys. The name predates the relay
 * (the UI tests build it by this name); it counts any session transport.
 */
data class FieldLanTransportCounters(
    val connectedPeerCount: Int = 0,
    val envelopesSent: Long = 0,
    val envelopesReceived: Long = 0,
    val envelopesDroppedQueueFull: Long = 0,
    val envelopesDroppedUnknownRecipient: Long = 0,
    val reconnectAttempts: Long = 0,
    val lastError: String? = null,
)

/**
 * Star-topology session transport carrying LAN envelopes (minimappr-ffi
 * `lan_envelope`) between the host and its joiners. Implementations:
 * the LAN WebSocket server (host) / client (joiner), and the cloud relay
 * (`KtorRelaySessionTransport`, which seals the same envelopes).
 * [send] never blocks: it enqueues or drops-and-counts, because it is
 * called from the device tick.
 */
interface FieldSessionTransport : AutoCloseable {
    fun start(listener: FieldSessionTransportListener)

    /**
     * `recipientNodeId` null = every connected phone (host) / the host (joiner).
     * `isBulkTraffic` is the device's `SendEnvelope.is_bulk_traffic` (clips):
     * the relay chunks it below control traffic; the LAN sends it as is.
     */
    fun send(recipientNodeId: UInt?, envelope: ByteArray, isBulkTraffic: Boolean)

    fun counters(): FieldLanTransportCounters

    /** Human-readable endpoint for the UI, e.g. "ws://192.168.1.30:47480". */
    val endpointDescription: String

    /**
     * True when joiners find this session on the local network (the host's
     * LAN server, which NSD advertises). Relay sessions are never advertised.
     */
    val advertisesLocally: Boolean
}

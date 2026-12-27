package com.minimappr.field.transport

import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeout
import java.util.concurrent.ConcurrentLinkedQueue

/** Records what a relay transport hands its device. */
class RecordingTransportListener : FieldSessionTransportListener {
    val envelopes = ConcurrentLinkedQueue<ByteArray>()
    val linkStates = ConcurrentLinkedQueue<Boolean>()
    /** Runs inside the report, after it was recorded. */
    @Volatile var onLinkState: (Boolean) -> Unit = {}
    val relaySessionCapReports = java.util.concurrent.atomic.AtomicInteger()

    override fun onEnvelopeReceived(envelope: ByteArray) {
        envelopes += envelope
    }

    override fun onLinkStateChanged(linkUp: Boolean) {
        linkStates += linkUp
        onLinkState(linkUp)
    }

    override fun onRelaySessionCapReached() {
        relaySessionCapReports.incrementAndGet()
    }

    fun receivedPayloads(): List<List<Byte>> = envelopes.map { lanEnvelopePayload(it).toList() }
}

private const val UNSEALED_LAN_ENVELOPE_VERSION: Byte = 0x80.toByte()
private const val LAN_KIND_FIELD_FRAME: Byte = 1
/** version + sender + recipient + sequence + kind (`lan_envelope.rs`). */
private const val LAN_ENVELOPE_HEADER_BYTES = 1 + 4 + 4 + 8 + 1
private const val BROADCAST_NODE_ID = UInt.MAX_VALUE

/**
 * An opaque `FieldFrame` LAN envelope: the relay link only reads the routing
 * prefix, so tests need no real `FieldMessage` inside.
 */
fun fieldFrameLanEnvelope(senderNodeId: UInt, recipientNodeId: UInt?, senderSequence: Long, payload: ByteArray): ByteArray {
    val envelope = ByteArray(LAN_ENVELOPE_HEADER_BYTES + payload.size)
    envelope[0] = UNSEALED_LAN_ENVELOPE_VERSION
    writeLittleEndian(envelope, 1, senderNodeId.toLong(), UInt.SIZE_BYTES)
    writeLittleEndian(envelope, 5, (recipientNodeId ?: BROADCAST_NODE_ID).toLong(), UInt.SIZE_BYTES)
    writeLittleEndian(envelope, 9, senderSequence, Long.SIZE_BYTES)
    envelope[LAN_ENVELOPE_HEADER_BYTES - 1] = LAN_KIND_FIELD_FRAME
    payload.copyInto(envelope, LAN_ENVELOPE_HEADER_BYTES)
    return envelope
}

private const val LAN_KIND_HELLO: Byte = 2
private const val SESSION_ID_BYTES = 16
private const val HELLO_PROTOCOL_VERSION = 1L

/** A LAN Hello as `lan_envelope.rs` encodes it (transport tests only read its routing). */
fun helloLanEnvelope(senderNodeId: UInt, sessionId: ByteArray): ByteArray {
    val envelope = ByteArray(LAN_ENVELOPE_HEADER_BYTES + SESSION_ID_BYTES + UInt.SIZE_BYTES + Short.SIZE_BYTES + 1)
    envelope[0] = UNSEALED_LAN_ENVELOPE_VERSION
    writeLittleEndian(envelope, 1, senderNodeId.toLong(), UInt.SIZE_BYTES)
    writeLittleEndian(envelope, 5, BROADCAST_NODE_ID.toLong(), UInt.SIZE_BYTES)
    envelope[LAN_ENVELOPE_HEADER_BYTES - 1] = LAN_KIND_HELLO
    sessionId.copyInto(envelope, LAN_ENVELOPE_HEADER_BYTES)
    writeLittleEndian(envelope, LAN_ENVELOPE_HEADER_BYTES + SESSION_ID_BYTES, senderNodeId.toLong(), UInt.SIZE_BYTES)
    writeLittleEndian(envelope, LAN_ENVELOPE_HEADER_BYTES + SESSION_ID_BYTES + UInt.SIZE_BYTES, HELLO_PROTOCOL_VERSION, Short.SIZE_BYTES)
    return envelope
}

fun lanEnvelopePayload(envelope: ByteArray): ByteArray = envelope.copyOfRange(LAN_ENVELOPE_HEADER_BYTES, envelope.size)

private fun writeLittleEndian(target: ByteArray, offset: Int, value: Long, byteCount: Int) {
    for (index in 0 until byteCount) target[offset + index] = (value ushr (index * Byte.SIZE_BITS)).toByte()
}

private const val CONDITION_POLL_INTERVAL_MILLISECONDS = 20L

/** Polls [condition] until true; fails the test with [description] after [timeoutMilliseconds]. */
suspend fun awaitCondition(description: String, timeoutMilliseconds: Long = 15_000, condition: () -> Boolean) {
    try {
        withTimeout(timeoutMilliseconds) { while (!condition()) delay(CONDITION_POLL_INTERVAL_MILLISECONDS) }
    } catch (timedOut: kotlinx.coroutines.TimeoutCancellationException) {
        throw AssertionError("timed out after $timeoutMilliseconds ms waiting for: $description", timedOut)
    }
}

/** Same lookup half, every secret digit changed: resolves, then fails the host's SPAKE2 check. */
fun wrongSecretFor(joinCode: String): String {
    val (lookup, secret) = joinCode.split('-', limit = 2)
    return lookup + "-" + secret.map { digit -> if (digit == '9') '0' else digit + 1 }.joinToString("")
}

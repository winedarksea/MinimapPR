package com.minimappr.field.transport

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.ffi.readLanEnvelopeRouting
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.cio.CIOApplicationEngine
import io.ktor.server.engine.EmbeddedServer
import io.ktor.server.engine.embeddedServer
import io.ktor.server.routing.routing
import io.ktor.server.websocket.DefaultWebSocketServerSession
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.readBytes
import kotlinx.atomicfu.atomic
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.util.concurrent.ConcurrentHashMap

private class JoinerConnection(val connectionId: Long, val outbound: Channel<ByteArray>) {
    /** Learned from the connection's Hello; null until then. */
    @Volatile
    var nodeId: UInt? = null
}

/**
 * Host side of the star: a Ktor CIO WebSocket server. Each joiner
 * connection is named by the sender of its Hello (see [bindNode]). Inbound envelopes
 * addressed to the host (or broadcast) go to the host's device; unicast to
 * another joiner is relayed. Joiner broadcasts are NOT relayed to other
 * joiners: a joiner's Hello is a broadcast, and a second joiner that has
 * not found its host would otherwise adopt the first joiner as host.
 *
 * Unsealed development transport (UI badge): no key exchange yet; the
 * device itself rejects a Hello with the wrong session id. TODO: join-code
 * SPAKE2 sealing (`session_crypto/join_code_key_exchange.rs`).
 */
class KtorHostWebSocketServer(
    private val ownNodeId: UInt,
    /** This host's session id: only a Hello for it (or a discovering all-zero one) binds a socket. */
    private val ownSessionId: ByteArray,
    private val configuration: FieldSessionConfiguration,
    private val bindAddress: String = ANY_ADDRESS,
    private val requestedPort: Int = configuration.hostListenPort,
    private val diagnosticLog: (String) -> Unit = {},
) : FieldSessionTransport {
    private val connections = ConcurrentHashMap<Long, JoinerConnection>()
    private val bindingLock = Any()
    private val nextConnectionId = atomic(0L)
    private val envelopesSent = atomic(0L)
    private val envelopesReceived = atomic(0L)
    private val droppedQueueFull = atomic(0L)
    private val droppedUnknownRecipient = atomic(0L)
    @Volatile private var lastError: String? = null
    @Volatile private var listener: FieldSessionTransportListener? = null
    private var server: EmbeddedServer<CIOApplicationEngine, CIOApplicationEngine.Configuration>? = null

    /** Port actually bound (differs from the request when it was 0). */
    @Volatile var boundPort: Int = 0
        private set

    override val endpointDescription: String get() = "ws://$bindAddress:$boundPort${configuration.webSocketPath}"

    override val advertisesLocally: Boolean get() = true

    override fun start(listener: FieldSessionTransportListener) {
        this.listener = listener
        val embedded = embeddedServer(CIO, port = requestedPort, host = bindAddress) {
            install(WebSockets) {
                pingPeriodMillis = configuration.webSocketPingIntervalMilliseconds
                timeoutMillis = configuration.webSocketTimeoutMilliseconds
            }
            routing {
                webSocket(configuration.webSocketPath) { serveJoiner(this) }
            }
        }
        embedded.start(wait = false)
        server = embedded
        boundPort = runBlocking { embedded.engine.resolvedConnectors().first().port }
        diagnosticLog("host WebSocket server listening on $endpointDescription")
    }

    private suspend fun serveJoiner(session: DefaultWebSocketServerSession) {
        val connection = JoinerConnection(nextConnectionId.incrementAndGet(), Channel(configuration.outboundQueueCapacityEnvelopes))
        connections[connection.connectionId] = connection
        val writer = session.launch {
            for (envelope in connection.outbound) {
                session.send(Frame.Binary(true, envelope))
                envelopesSent.incrementAndGet()
            }
        }
        try {
            for (frame in session.incoming) {
                if (frame is Frame.Binary) routeInbound(connection, frame.readBytes())
            }
        } catch (failure: Exception) {
            lastError = "joiner ${connection.nodeId}: ${failure.message}"
        } finally {
            connections.remove(connection.connectionId)
            connection.outbound.close()
            writer.cancel()
            diagnosticLog("joiner connection ${connection.connectionId} (node ${connection.nodeId}) closed")
        }
    }

    private fun routeInbound(connection: JoinerConnection, envelope: ByteArray) {
        val routing = runCatching { readLanEnvelopeRouting(envelope) }.getOrNull() ?: return
        envelopesReceived.incrementAndGet()
        routing.helloSessionId?.let { helloSessionId -> bindNode(connection, routing.senderNodeId, helloSessionId) }
        val recipient = routing.recipientNodeId
        if (recipient == null || recipient == ownNodeId) {
            deliverToOwnDevice(envelope)
            return
        }
        val target = connections.values.firstOrNull { it.nodeId == recipient }
        if (target == null) droppedUnknownRecipient.incrementAndGet() else enqueue(target, envelope)
    }

    /**
     * The newest connection to say Hello owns a node id. A joiner that
     * reconnects (it says Hello again after every link-up) is often back
     * before its old socket times out here, and unicasts must not go into
     * the dead one. A late Hello on the older socket never takes the id
     * back, and a Hello for another session (which the device rejects)
     * binds nothing. A discovering joiner's all-zero Hello binds, so the
     * host's answer reaches it.
     */
    private fun bindNode(connection: JoinerConnection, nodeId: UInt, helloSessionId: ByteArray) {
        val discovering = helloSessionId.all { it == 0.toByte() }
        if (!discovering && !helloSessionId.contentEquals(ownSessionId)) return
        synchronized(bindingLock) {
            val holder = connections.values.firstOrNull { it !== connection && it.nodeId == nodeId }
            if (holder != null && holder.connectionId > connection.connectionId) return
            if (holder != null) {
                holder.nodeId = null
                holder.outbound.close()
                diagnosticLog("node $nodeId moved from connection ${holder.connectionId} to ${connection.connectionId}")
            }
            connection.nodeId = nodeId
        }
    }

    private fun deliverToOwnDevice(envelope: ByteArray) {
        try {
            listener?.onEnvelopeReceived(envelope)
        } catch (failure: RuntimeException) {
            // A closed device during shutdown must not kill the server session.
            lastError = "device rejected envelope: ${failure.message}"
        }
    }

    private fun enqueue(connection: JoinerConnection, envelope: ByteArray) {
        if (connection.outbound.trySend(envelope).isFailure) droppedQueueFull.incrementAndGet()
    }

    /** LAN frames are not chunked or prioritised, so the bulk flag changes nothing here. */
    override fun send(recipientNodeId: UInt?, envelope: ByteArray, isBulkTraffic: Boolean) {
        if (recipientNodeId == null) {
            connections.values.forEach { enqueue(it, envelope) }
            return
        }
        val target = connections.values.firstOrNull { it.nodeId == recipientNodeId }
        if (target == null) droppedUnknownRecipient.incrementAndGet() else enqueue(target, envelope)
    }

    override fun counters() = FieldLanTransportCounters(
        connectedPeerCount = connections.values.count { it.nodeId != null },
        envelopesSent = envelopesSent.value,
        envelopesReceived = envelopesReceived.value,
        envelopesDroppedQueueFull = droppedQueueFull.value,
        envelopesDroppedUnknownRecipient = droppedUnknownRecipient.value,
        lastError = lastError,
    )

    override fun close() {
        listener = null
        server?.stop(SHUTDOWN_GRACE_MILLISECONDS, SHUTDOWN_TIMEOUT_MILLISECONDS)
        server = null
    }

    companion object {
        const val ANY_ADDRESS = "0.0.0.0"
        private const val SHUTDOWN_GRACE_MILLISECONDS = 100L
        private const val SHUTDOWN_TIMEOUT_MILLISECONDS = 1_000L
    }
}

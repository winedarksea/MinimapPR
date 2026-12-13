package com.minimappr.field.transport

import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.ApplicationCall
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.cio.CIOApplicationEngine
import io.ktor.server.engine.EmbeddedServer
import io.ktor.server.engine.embeddedServer
import io.ktor.server.request.receiveText
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.routing.delete
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import io.ktor.server.application.createRouteScopedPlugin
import io.ktor.server.websocket.DefaultWebSocketServerSession
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.CloseReason
import io.ktor.websocket.Frame
import io.ktor.websocket.close
import io.ktor.websocket.readBytes
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.security.SecureRandom
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

/**
 * Just enough of `field-relay-worker` (HTTP routes + the session Durable
 * Object's WebSocket relay) to drive real `FieldRelayLink`s over real
 * sockets, mirroring the Rust model in
 * `minimappr-ffi/tests/relay_link_support/mod.rs`: welcome / peer notices
 * as JSON text, binary frames routed by `decide_relay_delivery`'s rules,
 * resume tokens required to rebind a peer id. Of the usage caps only the
 * inbound message cap (sealed frames only): over it, frames are rejected
 * `session_message_cap_reached` and connects get HTTP 429 with the typed
 * refusal body, as the Worker does. No expiry enforcement beyond the join-code TTL, no D1: tests only.
 *
 * Refused connects are accepted then closed (the real Worker refuses the
 * upgrade); the link sees open-then-close either way and backs off.
 */
class InProcessFakeRelayWorker(
    private val joinCodeTimeToLiveMilliseconds: Long = 900_000,
    private val sessionTimeToLiveMilliseconds: Long = 86_400_000,
) : AutoCloseable {
    /** Per-session inbound sealed frames admitted before the cap refuses more; settable mid-test. */
    val maximumInboundMessagesPerSession = AtomicLong(Long.MAX_VALUE)
    /** When true, connects get the live-socket cap's 429 (a refusal that frees up). */
    val refuseConnectsAsBusy = java.util.concurrent.atomic.AtomicBoolean(false)
    private class PeerSocket(val role: String, val session: DefaultWebSocketServerSession)
    private class PeerBinding(val role: String, val resumeToken: String)
    private class JoinCode(val relaySessionName: String, val expiresAtUnixMilliseconds: Long)

    private class RelaySession(val name: String, val fieldSessionIdHex: String, val hostToken: String) {
        val roleByToken = ConcurrentHashMap<String, String>()
        val bindings = HashMap<UInt, PeerBinding>()
        val sockets = HashMap<UInt, PeerSocket>()
        val lock = Mutex()
        val inboundMessages = AtomicLong()
        fun hostPeerId(): UInt? = sockets.entries.firstOrNull { it.value.role == ROLE_HOST }?.key
    }

    private val random = SecureRandom()
    private val sessions = ConcurrentHashMap<String, RelaySession>()
    private val joinCodes = ConcurrentHashMap<String, JoinCode>()
    private var server: EmbeddedServer<CIOApplicationEngine, CIOApplicationEngine.Configuration>? = null

    val sealedFramesRelayed = AtomicLong()
    val keyExchangeFramesRelayed = AtomicLong()
    /** Sealed bodies starting with the unsealed LAN envelope version byte: must stay 0. */
    val sealedBodiesLookingUnsealed = AtomicLong()
    val framesRejected = AtomicLong()
    /** Connects answered with a 429 refusal (either cap). */
    val connectsRefused = AtomicLong()
    /** When true, `POST /v1/sessions/{name}/join-codes` answers 503 (a relay outage during "new code"). */
    val refuseJoinCodeIssue = java.util.concurrent.atomic.AtomicBoolean(false)

    var port: Int = 0
        private set

    val baseUrl: RelayBaseUrl get() = RelayBaseUrl.parse("http://$LOOPBACK_ADDRESS:$port")

    fun start(): InProcessFakeRelayWorker {
        val embedded = embeddedServer(CIO, port = 0, host = LOOPBACK_ADDRESS) {
            install(WebSockets)
            routing {
                get("/v1/health") { call.respondText("ok") }
                post("/v1/sessions") { createSession(call) }
                post("/v1/sessions/{name}/join-codes") { issueJoinCode(call) }
                delete("/v1/join-codes/{lookup}") { revokeJoinCode(call) }
                post("/v1/join") { resolveJoinCode(call) }
                route("/v1/relay/{name}/connect") {
                    install(refuseConnectsOverMessageCap)
                    webSocket { serveConnection(this) }
                }
            }
        }
        embedded.start(wait = false)
        server = embedded
        port = runBlocking { embedded.engine.resolvedConnectors().first().port }
        return this
    }

    private val refuseConnectsOverMessageCap = createRouteScopedPlugin("RefuseConnectsOverMessageCap") {
        onCall { call ->
            val session = sessions[call.parameters["name"]] ?: return@onCall
            val reason = when {
                session.inboundMessages.get() >= maximumInboundMessagesPerSession.get() -> "session_message_cap_reached"
                refuseConnectsAsBusy.get() -> "session_connection_cap_reached"
                else -> return@onCall
            }
            connectsRefused.incrementAndGet()
            // `minimappr_relay_wire::ConnectionRefusalBody`, as the Worker answers.
            call.respondText(
                """{"error":"${reason.replace('_', ' ')}","refusal_reason":"$reason"}""",
                ContentType.Application.Json,
                HttpStatusCode.TooManyRequests,
            )
        }
    }

    /** Server-side socket drop (no notice to the peer first), as a network blip. */
    suspend fun dropPeerSocket(peerId: UInt) {
        val socket = sessions.values.firstNotNullOfOrNull { session -> session.lock.withLock { session.sockets[peerId] } }
        socket?.session?.close(CloseReason(CloseReason.Codes.GOING_AWAY, "test drop"))
    }

    override fun close() {
        server?.stop(SHUTDOWN_GRACE_MILLISECONDS, SHUTDOWN_TIMEOUT_MILLISECONDS)
        server = null
    }

    private suspend fun createSession(call: ApplicationCall) {
        val body = call.receiveText()
        val sessionIdHex = jsonString(body, "field_session_id_hex")?.lowercase()
        if (sessionIdHex == null || sessionIdHex.length != FIELD_SESSION_ID_HEX_LENGTH) return respondError(call, HttpStatusCode.BadRequest, "malformed body")
        val session = RelaySession(randomHex(TOKEN_BYTES), sessionIdHex, randomHex(TOKEN_BYTES))
        val nodeToken = randomHex(TOKEN_BYTES)
        val viewerToken = randomHex(TOKEN_BYTES)
        session.roleByToken[session.hostToken] = ROLE_HOST
        session.roleByToken[nodeToken] = ROLE_NODE
        session.roleByToken[viewerToken] = ROLE_VIEWER
        sessions[session.name] = session
        val joinCodeJson = if (jsonBoolean(body, "issue_join_code") == true) issuedJoinCodeJson(session.name) else "null"
        val expiresAt = System.currentTimeMillis() + sessionTimeToLiveMilliseconds
        call.respondText(
            """{"relay_session_name":"${session.name}","host_token":"${session.hostToken}","node_token":"$nodeToken",""" +
                """"viewer_token":"$viewerToken","session_expires_at_unix_ms":$expiresAt,"join_code":$joinCodeJson}""",
            ContentType.Application.Json,
        )
    }

    private suspend fun issueJoinCode(call: ApplicationCall) {
        val session = sessions[call.parameters["name"]] ?: return respondError(call, HttpStatusCode.NotFound, "unknown relay session")
        if (bearer(call) != session.hostToken) return respondError(call, HttpStatusCode.Forbidden, "host token required")
        if (refuseJoinCodeIssue.get()) return respondError(call, HttpStatusCode.ServiceUnavailable, "join code issue refused (test)")
        call.respondText(issuedJoinCodeJson(session.name), ContentType.Application.Json)
    }

    private suspend fun revokeJoinCode(call: ApplicationCall) {
        val lookup = call.parameters["lookup"]?.uppercase().orEmpty()
        val code = joinCodes[lookup] ?: return respondError(call, HttpStatusCode.NotFound, "unknown join code")
        if (bearer(call) != sessions[code.relaySessionName]?.hostToken) return respondError(call, HttpStatusCode.Forbidden, "host token required")
        joinCodes.remove(lookup)
        call.respond(HttpStatusCode.NoContent)
    }

    private suspend fun resolveJoinCode(call: ApplicationCall) {
        val body = call.receiveText()
        if (jsonString(body, "requested_role") == ROLE_HOST) return respondError(call, HttpStatusCode.Forbidden, "join codes never grant the host role")
        val lookup = jsonString(body, "lookup_code")?.uppercase().orEmpty()
        val code = joinCodes[lookup] ?: return respondError(call, HttpStatusCode.NotFound, "unknown join code")
        if (code.expiresAtUnixMilliseconds <= System.currentTimeMillis()) return respondError(call, HttpStatusCode.Gone, "join code expired")
        val session = sessions.getValue(code.relaySessionName)
        val roleToken = randomHex(TOKEN_BYTES)
        session.roleByToken[roleToken] = ROLE_NODE
        call.respondText(
            """{"relay_session_name":"${session.name}","field_session_id_hex":"${session.fieldSessionIdHex}",""" +
                """"role_token":"$roleToken","role":"$ROLE_NODE"}""",
            ContentType.Application.Json,
        )
    }

    private suspend fun serveConnection(socket: DefaultWebSocketServerSession) {
        val session = sessions[socket.call.parameters["name"]] ?: return socket.close(CloseReason(CloseReason.Codes.VIOLATED_POLICY, "unknown relay session"))
        val query = socket.call.request.queryParameters
        val peerId = query["peer"]?.toUIntOrNull() ?: return socket.close(CloseReason(CloseReason.Codes.VIOLATED_POLICY, "missing or invalid peer id"))
        val role = session.roleByToken[query["token"].orEmpty()] ?: return socket.close(CloseReason(CloseReason.Codes.VIOLATED_POLICY, "invalid role token"))
        val accepted = session.lock.withLock { admit(session, peerId, role, query["resume"], socket) }
        if (!accepted) return socket.close(CloseReason(CloseReason.Codes.VIOLATED_POLICY, "peer id already bound; resume token required"))
        try {
            for (frame in socket.incoming) {
                when (frame) {
                    is Frame.Binary -> session.lock.withLock { route(session, peerId, role, frame.readBytes()) }
                    is Frame.Text -> session.lock.withLock { reject(socket, "text_frames_not_accepted", null) }
                    else -> Unit
                }
            }
        } finally {
            session.lock.withLock {
                if (session.sockets[peerId]?.session === socket) {
                    session.sockets.remove(peerId)
                    notifyOthers(session, peerId, """{"notice":"peer_left","peer_id":$peerId}""")
                }
            }
        }
    }

    private suspend fun admit(session: RelaySession, peerId: UInt, role: String, presentedResume: String?, socket: DefaultWebSocketServerSession): Boolean {
        val bound = session.bindings[peerId]
        if (bound != null && (bound.role != role || bound.resumeToken != presentedResume)) return false
        if (role == ROLE_HOST && session.hostPeerId().let { it != null && it != peerId }) return false
        val resumeToken = randomHex(TOKEN_BYTES)
        session.bindings[peerId] = PeerBinding(role, resumeToken)
        session.sockets.put(peerId, PeerSocket(role, socket))?.session?.close(CloseReason(CloseReason.Codes.NORMAL, "replaced by resumed connection"))
        val hostPeerId = if (role == ROLE_HOST) peerId else session.hostPeerId()
        val connectedPeerIds = session.sockets.keys.filter { it != peerId }.sorted().joinToString(",")
        socket.send(
            Frame.Text(
                """{"notice":"welcome","peer_id":$peerId,"role":"$role","resume_token":"$resumeToken",""" +
                    """"host_peer_id":${hostPeerId ?: "null"},"usage":{"inbound_messages":0,"inbound_bytes":0,"peer_bindings":${session.bindings.size}},""" +
                    """"limits":$LIMITS_JSON,"connected_peer_ids":[$connectedPeerIds]}""",
            ),
        )
        notifyOthers(session, peerId, """{"notice":"peer_joined","peer_id":$peerId,"role":"$role"}""")
        return true
    }

    /** `minimappr_relay_wire::decide_relay_delivery`, restated. */
    private suspend fun route(session: RelaySession, senderPeerId: UInt, senderRole: String, frame: ByteArray) {
        val sender = session.sockets[senderPeerId] ?: return
        if (frame.size < RELAY_FRAME_HEADER_BYTES || frame[0] != RELAY_FRAME_VERSION || frame.size > MAXIMUM_FRAME_BYTES) {
            return reject(sender.session, "malformed_relay_frame", null)
        }
        val kind = frame[1]
        val headerSender = readLittleEndianUInt(frame, HEADER_SENDER_OFFSET)
        val recipient = readLittleEndianUInt(frame, HEADER_RECIPIENT_OFFSET)
        if (headerSender != senderPeerId) return reject(sender.session, "sender_peer_id_mismatch", recipient)
        val recipients: List<UInt> = when (kind) {
            FRAME_KIND_SEALED_ENVELOPE -> {
                if (session.inboundMessages.get() >= maximumInboundMessagesPerSession.get()) {
                    return reject(sender.session, "session_message_cap_reached", null)
                }
                session.inboundMessages.incrementAndGet()
                if (senderRole == ROLE_VIEWER) return reject(sender.session, "role_may_not_send_sealed_frames", recipient)
                sealedFramesRelayed.incrementAndGet()
                if (frame.size > RELAY_FRAME_HEADER_BYTES && frame[RELAY_FRAME_HEADER_BYTES] == UNSEALED_LAN_ENVELOPE_VERSION) sealedBodiesLookingUnsealed.incrementAndGet()
                if (recipient == BROADCAST_PEER_ID) session.sockets.keys.filter { it != senderPeerId } else listOf(recipient)
            }
            FRAME_KIND_JOIN_CODE_KEY_EXCHANGE -> {
                keyExchangeFramesRelayed.incrementAndGet()
                if (senderRole == ROLE_HOST) {
                    if (recipient == BROADCAST_PEER_ID) return reject(sender.session, "key_exchange_may_not_broadcast", recipient)
                    listOf(recipient)
                } else {
                    val host = session.hostPeerId() ?: return reject(sender.session, "no_host_connected", recipient)
                    if (recipient != host) return reject(sender.session, "key_exchange_must_target_host", recipient)
                    listOf(host)
                }
            }
            else -> return reject(sender.session, "malformed_relay_frame", null)
        }
        for (peerId in recipients) session.sockets[peerId]?.session?.send(Frame.Binary(true, frame))
    }

    private suspend fun reject(socket: DefaultWebSocketServerSession, reason: String, recipient: UInt?) {
        framesRejected.incrementAndGet()
        socket.send(Frame.Text("""{"notice":"frame_rejected","reason":"$reason","recipient_peer_id":${recipient ?: "null"}}"""))
    }

    private suspend fun notifyOthers(session: RelaySession, exceptPeerId: UInt, noticeJson: String) {
        for ((peerId, socket) in session.sockets) {
            if (peerId != exceptPeerId) runCatching { socket.session.send(Frame.Text(noticeJson)) }
        }
    }

    private fun issuedJoinCodeJson(relaySessionName: String): String {
        val lookup = generateSequence { JOIN_CODE_LOOKUP_ALPHABET[random.nextInt(JOIN_CODE_LOOKUP_ALPHABET.length)] }
            .take(JOIN_CODE_LOOKUP_LENGTH).joinToString("")
        val expiresAt = System.currentTimeMillis() + joinCodeTimeToLiveMilliseconds
        joinCodes[lookup] = JoinCode(relaySessionName, expiresAt)
        return """{"lookup_code":"$lookup","expires_at_unix_ms":$expiresAt}"""
    }

    private suspend fun respondError(call: ApplicationCall, status: HttpStatusCode, message: String) =
        call.respondText("""{"error":"$message"}""", ContentType.Application.Json, status)

    private fun bearer(call: ApplicationCall): String? = call.request.headers["Authorization"]?.removePrefix("Bearer ")

    private fun randomHex(byteCount: Int): String = ByteArray(byteCount).also(random::nextBytes).joinToString("") { "%02x".format(it) }

    private companion object {
        const val LOOPBACK_ADDRESS = "127.0.0.1"
        const val ROLE_HOST = "host"
        const val ROLE_NODE = "node"
        const val ROLE_VIEWER = "viewer"
        const val TOKEN_BYTES = 16
        const val FIELD_SESSION_ID_HEX_LENGTH = 32
        const val JOIN_CODE_LOOKUP_LENGTH = 4
        const val JOIN_CODE_LOOKUP_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
        const val RELAY_FRAME_VERSION: Byte = 1
        const val RELAY_FRAME_HEADER_BYTES = 10
        const val HEADER_SENDER_OFFSET = 2
        const val HEADER_RECIPIENT_OFFSET = 6
        const val FRAME_KIND_SEALED_ENVELOPE: Byte = 1
        const val FRAME_KIND_JOIN_CODE_KEY_EXCHANGE: Byte = 2
        const val UNSEALED_LAN_ENVELOPE_VERSION: Byte = 0x80.toByte()
        const val MAXIMUM_FRAME_BYTES = 65_536
        val BROADCAST_PEER_ID = UInt.MAX_VALUE
        /** The deployed caps (`wrangler.toml`), message cap raised as the bench does. */
        const val LIMITS_JSON = """{"maximum_inbound_messages_per_session":1000000,"maximum_inbound_bytes_per_session":268435456,""" +
            """"maximum_frame_bytes":65536,"maximum_connections_per_session":64,"maximum_peer_bindings_per_session":256}"""
        const val SHUTDOWN_GRACE_MILLISECONDS = 100L
        const val SHUTDOWN_TIMEOUT_MILLISECONDS = 1_000L

        fun jsonString(json: String, key: String): String? = Regex("\"$key\"\\s*:\\s*\"([^\"]*)\"").find(json)?.groupValues?.get(1)

        fun jsonBoolean(json: String, key: String): Boolean? = Regex("\"$key\"\\s*:\\s*(true|false)").find(json)?.groupValues?.get(1)?.toBooleanStrict()

        fun readLittleEndianUInt(bytes: ByteArray, offset: Int): UInt =
            (0 until UInt.SIZE_BYTES).fold(0u) { value, index -> value or ((bytes[offset + index].toUInt() and 0xFFu) shl (index * Byte.SIZE_BITS)) }
    }
}

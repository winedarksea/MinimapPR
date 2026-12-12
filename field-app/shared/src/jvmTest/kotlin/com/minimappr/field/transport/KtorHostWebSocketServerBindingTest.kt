package com.minimappr.field.transport

import com.minimappr.field.FieldSessionConfiguration
import io.ktor.client.plugins.websocket.DefaultClientWebSocketSession
import io.ktor.client.plugins.websocket.webSocketSession
import io.ktor.websocket.Frame
import io.ktor.websocket.readBytes
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertNull

/**
 * Which socket owns a joiner's node id on the host's LAN server: the newest
 * connection's Hello for this session. A late Hello on the older socket,
 * or a Hello for another session, must not take the binding.
 */
class KtorHostWebSocketServerBindingTest {
    private val configuration = FieldSessionConfiguration(hostListenPort = 0)
    private val hostSessionId = ByteArray(SESSION_ID_BYTES) { 0x3A }
    private val server = KtorHostWebSocketServer(HOST_NODE_ID, hostSessionId, configuration, bindAddress = LOOPBACK, requestedPort = 0)
    private val client = createJvmWebSocketHttpClient(configuration)

    private val hostDevice = RecordingTransportListener()
    private var hellosSent = 0

    init {
        server.start(hostDevice)
    }

    @AfterTest
    fun tearDown() {
        client.close()
        server.close()
    }

    private suspend fun openSocket(): DefaultClientWebSocketSession =
        client.webSocketSession(host = LOOPBACK, port = server.boundPort, path = configuration.webSocketPath)

    /** Returns once the server has routed it (binding happens before delivery). */
    private suspend fun DefaultClientWebSocketSession.sayHello(sessionId: ByteArray) {
        send(Frame.Binary(true, helloLanEnvelope(JOINER_NODE_ID, sessionId)))
        hellosSent += 1
        awaitCondition("the server routed Hello $hellosSent") { hostDevice.envelopes.size >= hellosSent }
    }

    private suspend fun DefaultClientWebSocketSession.nextBinaryOrNull(): ByteArray? = withTimeoutOrNull(RECEIVE_TIMEOUT_MILLISECONDS) {
        var received: ByteArray? = null
        while (received == null) {
            val frame = incoming.receive()
            if (frame is Frame.Binary) received = frame.readBytes()
        }
        received
    }

    private fun unicastFromHost(sequence: Long): ByteArray {
        val envelope = fieldFrameLanEnvelope(HOST_NODE_ID, JOINER_NODE_ID, sequence, byteArrayOf(sequence.toByte()))
        server.send(JOINER_NODE_ID, envelope, isBulkTraffic = false)
        return envelope
    }

    @Test
    fun aLateHelloOnTheOlderSocketDoesNotStealTheNewerBinding() = runBlocking {
        val older = openSocket()
        older.sayHello(hostSessionId)
        val newer = openSocket()
        newer.sayHello(hostSessionId)
        val first = unicastFromHost(1)
        assertContentEquals(first, newer.nextBinaryOrNull(), "the newer connection owns the node id")

        older.sayHello(hostSessionId)
        val second = unicastFromHost(2)
        assertContentEquals(second, newer.nextBinaryOrNull(), "a late Hello on the older socket changes nothing")
        assertNull(older.nextBinaryOrNull(), "the displaced socket gets no unicast")
    }

    @Test
    fun aHelloForAnotherSessionBindsNothing() = runBlocking {
        val live = openSocket()
        live.sayHello(hostSessionId)
        val first = unicastFromHost(1)
        assertContentEquals(first, live.nextBinaryOrNull())

        val stale = openSocket()
        stale.sayHello(ByteArray(SESSION_ID_BYTES) { 0x11 })
        val second = unicastFromHost(2)
        assertContentEquals(second, live.nextBinaryOrNull(), "a wrong-session Hello leaves the live binding alone")
        assertNull(stale.nextBinaryOrNull())
    }

    private companion object {
        const val LOOPBACK = "127.0.0.1"
        const val SESSION_ID_BYTES = 16
        const val HOST_NODE_ID = 0x0A00_0001u
        const val JOINER_NODE_ID = 0x0B00_0002u
        const val RECEIVE_TIMEOUT_MILLISECONDS = 1_000L
    }
}

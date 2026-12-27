package com.minimappr.field.session

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.transport.FieldSessionTransportListener
import com.minimappr.field.transport.KtorJoinerWebSocketClient
import com.minimappr.field.transport.createJvmWebSocketHttpClient
import java.net.InetAddress
import java.net.ServerSocket
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking

class LanHostFirstAnswerTest {
    private val timeoutMilliseconds = 2_500L

    @Test
    fun anAddressWhereNothingListensFailsInTimeAfterSeveralAttempts() = runBlocking {
        val configuration = FieldSessionConfiguration(joinerReconnectDelayMilliseconds = 200)
        val unusedPort = ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { it.localPort }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val client = KtorJoinerWebSocketClient("127.0.0.1", unusedPort, configuration, { createJvmWebSocketHttpClient(configuration) }, scope)
        client.start(object : FieldSessionTransportListener {
            override fun onEnvelopeReceived(envelope: ByteArray) = Unit
            override fun onLinkStateChanged(linkUp: Boolean) = Unit
        })
        val status = flow {
            while (true) {
                emit(FieldSessionStatus(transport = client.counters()))
                delay(50)
            }
        }
        try {
            val failure = assertFailsWith<SessionEntryFailedException> { requireFirstAnswerFromLanHost(status, "127.0.0.1:$unusedPort", timeoutMilliseconds) }
            assertEquals(SessionEntryFailure.NoHostAtAddress("127.0.0.1:$unusedPort"), failure.failure)
            assertTrue(client.counters().reconnectAttempts > 1)
        } finally {
            client.close()
            scope.cancel()
        }
    }

    @Test
    fun aHostThatAnsweredOnceIsWaitedForHoweverLongTheLinkIsDownLater() = runBlocking {
        val answeredThenLost = flow {
            emit(FieldSessionStatus())
            emit(FieldSessionStatus(transport = FieldLanTransportCounters(connectedPeerCount = 1)))
            while (true) {
                emit(FieldSessionStatus())
                delay(50)
            }
        }
        requireFirstAnswerFromLanHost(answeredThenLost, "192.0.2.7:47480", timeoutMilliseconds)
    }

    @Test
    fun theUserWaitsTwentyToThirtySeconds() {
        assertTrue(FieldSessionConfiguration().lanHostFirstAnswerTimeoutMilliseconds in 20_000..30_000)
    }
}

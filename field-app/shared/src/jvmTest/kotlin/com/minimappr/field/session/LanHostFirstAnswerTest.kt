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
    private val foundSessionIdHex = "00112233445566778899aabbccddeeff"
    private val noAnswer = SessionEntryFailure.NoHostAtAddress("192.0.2.7:47480", addressWasTyped = true)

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
            val failure = assertFailsWith<SessionEntryFailedException> { requireFirstAnswerFromLanHost(status, noAnswer, timeoutMilliseconds) }
            assertEquals(noAnswer, failure.failure)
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
        requireFirstAnswerFromLanHost(answeredThenLost, noAnswer, timeoutMilliseconds)
    }

    /** What a join of [hostAddress] says when nobody answers, from the opener the app uses. Nothing is sent: the client is never started. */
    private suspend fun explanationWhenNobodyAnswers(hostAddress: String?, sessionIdHex: String?): String {
        val configuration = FieldSessionConfiguration()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val opener = FieldSessionTransportOpener(
            configuration, { createJvmWebSocketHttpClient(configuration) }, scope, discoverLanHost = { DiscoveredLanHostAddress("192.0.2.7:47480", foundSessionIdHex) },
        )
        val launch = SessionLaunchParameters(
            role = SessionLaunchRole.JOIN, hostAddress = hostAddress, expectedSessionIdHex = sessionIdHex, airTemperatureC = 20.0, runId = "no-answer-test",
        )
        return try {
            opener.open(launch).use { checkNotNull(it.noAnswerFromLanHost).userFacingExplanation }
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun onlySomebodyWhoTypedTheAddressIsToldToCheckIt() = runBlocking {
        val typed = explanationWhenNobodyAnswers("192.0.2.7:47480", sessionIdHex = null)
        assertTrue("192.0.2.7:47480" in typed && "Check the address" in typed, typed)
        val found = listOf(explanationWhenNobodyAnswers("192.0.2.7:47480", foundSessionIdHex), explanationWhenNobodyAnswers(null, sessionIdHex = null))
        found.forEach { assertTrue("address" !in it && "192.0.2.7" !in it && "still hosting" in it, it) }
    }

    @Test
    fun theUserWaitsTwentyToThirtySeconds() {
        assertTrue(FieldSessionConfiguration().lanHostFirstAnswerTimeoutMilliseconds in 20_000..30_000)
    }
}

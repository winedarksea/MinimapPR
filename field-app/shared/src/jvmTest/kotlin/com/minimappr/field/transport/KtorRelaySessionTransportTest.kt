package com.minimappr.field.transport

import kotlinx.coroutines.runBlocking
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

/**
 * Real `FieldRelayLink`s over real sockets through [InProcessFakeRelayWorker]:
 * host + two code joiners exchange sealed envelopes (one past the 64 KiB
 * relay frame cap, so chunked), a wrong code fails before any link-up, a
 * reissued code retires the old one, and a dropped socket resumes.
 */
class KtorRelaySessionTransportTest {
    private val relay = InProcessFakeRelayWorker().start()
    private val harness = RelaySessionHarness(relay.baseUrl)

    @AfterTest
    fun tearDown() {
        harness.close()
        relay.close()
    }

    @Test
    fun hostAndTwoCodeJoinersExchangeSealedEnvelopes() = runBlocking {
        val host = harness.openHost()
        val code = harness.currentJoinCode()
        val first = harness.joinWithCode(code)
        val second = harness.joinWithCode(code)
        awaitCondition("host sees both joiners") { host.transport.state.value.connectedPeerIds.containsAll(listOf(first.nodeId, second.nodeId)) }
        assertEquals(listOf(true), first.listener.linkStates.toList(), "joiner link comes up once, after admission")

        val broadcast = byteArrayOf(1, 2, 3)
        host.transport.send(null, fieldFrameLanEnvelope(harness.hostIdentity.nodeId, null, 1, broadcast), isBulkTraffic = false)
        awaitCondition("both joiners get the host broadcast") {
            listOf(first, second).all { joiner -> joiner.listener.receivedPayloads().contains(broadcast.toList()) }
        }

        val toHost = byteArrayOf(9, 8, 7)
        first.transport.send(null, fieldFrameLanEnvelope(first.nodeId, harness.hostIdentity.nodeId, 1, toHost), isBulkTraffic = false)
        val clip = Random(seed = 7).nextBytes(BULK_ENVELOPE_PAYLOAD_BYTES)
        second.transport.send(null, fieldFrameLanEnvelope(second.nodeId, harness.hostIdentity.nodeId, 1, clip), isBulkTraffic = true)
        awaitCondition("host gets the control envelope and the reassembled clip") {
            val payloads = harness.hostListener.receivedPayloads()
            payloads.contains(toHost.toList()) && payloads.contains(clip.toList())
        }

        val hostClipCopy = harness.hostListener.envelopes.first { lanEnvelopePayload(it).size == clip.size }
        assertContentEquals(clip, lanEnvelopePayload(hostClipCopy))
        assertTrue(second.transport.linkStatus().chunksSent > 1u, "the clip crossed the relay as chunks")
        assertTrue(relay.sealedFramesRelayed.get() > 0)
        assertTrue(relay.keyExchangeFramesRelayed.get() > 0, "joiners got the key by SPAKE2 over the relay")
        assertEquals(0L, relay.sealedBodiesLookingUnsealed.get(), "no LAN envelope crossed the relay unsealed")
        assertEquals(0, host.joinCodes.display.value?.failedAttempts)
        assertEquals(2, host.transport.counters().connectedPeerCount)
    }

    @Test
    fun wrongCodeFailsCleanlyBeforeLinkUpAndCountsAtTheHost() = runBlocking {
        val host = harness.openHost()
        val code = harness.currentJoinCode()
        val wrongCode = wrongSecretFor(code)
        assertNotEquals(code, wrongCode)

        val failure = assertFailsWith<RelaySessionEntryException> { harness.joinWithCode(wrongCode) }
        assertEquals(RelaySessionEntryFailure.JoinCodeRejectedByHost, failure.failure)
        awaitCondition("host counts the wrong attempt") { host.joinCodes.display.value?.failedAttempts == 1 }
        assertFalse(host.joinCodes.display.value!!.exhausted)

        val admitted = harness.joinWithCode(code)
        assertTrue(admitted.transport.state.value.linkReady, "the right code still admits after one wrong attempt")
    }

    @Test
    fun unknownMalformedAndReissuedCodesAreTypedFailures() = runBlocking {
        harness.openHost()
        val firstCode = harness.currentJoinCode()

        val malformed = assertFailsWith<RelaySessionEntryException> { harness.opener.resolveJoinCode("not a code") }
        assertIs<RelaySessionEntryFailure.JoinCodeMalformed>(malformed.failure)

        val reissued = harness.host.joinCodes.reissue()
        assertNotEquals(firstCode, reissued.displayText)
        val revoked = assertFailsWith<RelaySessionEntryException> { harness.opener.resolveJoinCode(firstCode) }
        assertEquals(RelaySessionEntryFailure.JoinCodeUnknown, revoked.failure)

        val joiner = harness.joinWithCode(reissued.displayText)
        assertTrue(joiner.transport.state.value.linkReady)
    }

    @Test
    fun failedReissueKeepsTheShownCodeResolvableAndAdmitting() = runBlocking {
        harness.openHost()
        val firstCode = harness.currentJoinCode()

        relay.refuseJoinCodeIssue.set(true)
        assertFailsWith<RelaySessionEntryException> { harness.host.joinCodes.reissue() }
        assertEquals(firstCode, harness.currentJoinCode(), "the old code stays on screen")
        relay.refuseJoinCodeIssue.set(false)

        val joiner = harness.joinWithCode(firstCode)
        assertTrue(joiner.transport.state.value.linkReady, "the code still on screen still admits")
    }

    @Test
    fun droppedJoinerSocketResumesWithoutANewCodeExchange() = runBlocking {
        harness.openHost()
        val joiner = harness.joinWithCode(harness.currentJoinCode())
        val reconnectsBefore = joiner.transport.state.value.reconnectAttempts

        relay.dropPeerSocket(joiner.nodeId)
        // The listener's record, not the state: a poll can miss a link that is down only for the first backoff.
        awaitCondition("joiner link goes down and resumes") { joiner.listener.linkStates.size >= 3 && joiner.transport.state.value.linkReady }
        assertTrue(joiner.transport.state.value.reconnectAttempts > reconnectsBefore)
        assertEquals(listOf(true, false, true), joiner.listener.linkStates.toList())
        assertEquals(RelayJoinerAdmission.ACCEPTED, joiner.transport.state.value.joinerAdmission)

        val afterResume = byteArrayOf(4, 4, 4)
        joiner.transport.send(null, fieldFrameLanEnvelope(joiner.nodeId, harness.hostIdentity.nodeId, 2, afterResume), isBulkTraffic = false)
        awaitCondition("host gets an envelope sent after the resume") { harness.hostListener.receivedPayloads().contains(afterResume.toList()) }
    }

    @Test
    fun droppedHostSocketResumesStillCountingTheJoinerThatStayedUp() = runBlocking {
        val host = harness.openHost()
        val joiner = harness.joinWithCode(harness.currentJoinCode())
        awaitCondition("host counts the joiner") { host.transport.counters().connectedPeerCount == 1 }
        val reconnectsBefore = host.transport.state.value.reconnectAttempts

        relay.dropPeerSocket(harness.hostIdentity.nodeId)
        awaitCondition("host reconnects") {
            host.transport.state.value.reconnectAttempts > reconnectsBefore && host.transport.state.value.socketWelcomed
        }
        awaitCondition("joiner link back up") { joiner.transport.state.value.linkReady }
        assertEquals(1, host.transport.counters().connectedPeerCount, "the welcome's peer list keeps the joiner counted")
    }

    @Test
    fun sessionMessageCapFrameRejectionReachesTheHostListenerOnce() = runBlocking {
        val host = harness.openHost()
        harness.joinWithCode(harness.currentJoinCode())
        relay.maximumInboundMessagesPerSession.set(0)
        repeat(CAPPED_SENDS) { sequence ->
            host.transport.send(null, fieldFrameLanEnvelope(harness.hostIdentity.nodeId, null, sequence + 1L, byteArrayOf(1)), isBulkTraffic = false)
        }
        awaitCondition("the relay rejects frames over the cap") { relay.framesRejected.get() >= CAPPED_SENDS }
        // The state last: it changes only after the listener was told.
        awaitCondition("the state shows the cap") { host.transport.state.value.relaySessionCapReached }
        assertEquals(1, harness.hostListener.relaySessionCapReports.get(), "reported once, not once per rejected frame")
    }

    @Test
    fun aConnectRefusedWith429ReachesTheHostListener() = runBlocking {
        val host = harness.openHost()
        awaitRelayAdmission(host)
        relay.maximumInboundMessagesPerSession.set(0)
        relay.dropPeerSocket(harness.hostIdentity.nodeId)
        awaitCondition("the reconnect is refused with 429") { host.transport.state.value.relaySessionCapReached }
        assertEquals(1, harness.hostListener.relaySessionCapReports.get(), "reported before the state shows it")
        assertFalse(host.transport.state.value.socketWelcomed)
        // The cap never resets: several backoff periods later there was still only the one refused connect.
        kotlinx.coroutines.delay(LIFETIME_CAP_NO_RECONNECT_WAIT_MILLISECONDS)
        assertEquals(1L, relay.connectsRefused.get(), "no reconnect after a lifetime cap")
        assertTrue(host.transport.linkStatus().relaySessionCapReached)
    }

    @Test
    fun aBusyRelaysConnectRefusalIsAnOrdinaryReconnect() = runBlocking {
        val host = harness.openHost()
        awaitRelayAdmission(host)
        relay.refuseConnectsAsBusy.set(true)
        val reconnectsBefore = host.transport.state.value.reconnectAttempts
        relay.dropPeerSocket(harness.hostIdentity.nodeId)
        awaitCondition("the busy refusal is retried") { host.transport.state.value.reconnectAttempts > reconnectsBefore + 1 }
        assertEquals(0, harness.hostListener.relaySessionCapReports.get(), "the live-socket cap frees up: never latched")
        assertFalse(host.transport.state.value.relaySessionCapReached)
        relay.refuseConnectsAsBusy.set(false)
        awaitCondition("the host reconnects once the relay has room") { host.transport.state.value.socketWelcomed }
    }

    @Test
    fun aRefusalWrappedByTheEngineIsStillFound() {
        val refusal = RelayConnectRefusedException(429, "{}")
        val wrapped = IllegalStateException("engine", java.io.IOException("okhttp", refusal))
        assertEquals(refusal, relayConnectRefusalIn(wrapped))
        assertEquals(null, relayConnectRefusalIn(IllegalStateException("no refusal")))
    }

    @Test
    fun healthCheckAnswersAgainstTheRelay() = runBlocking {
        val client = createJvmWebSocketHttpClient(com.minimappr.field.FieldSessionConfiguration())
        try {
            assertTrue(RelayHttpApiClient(relay.baseUrl, client).isHealthy())
            val unreachable = RelayBaseUrl.parse("http://127.0.0.1:1")
            assertFalse(RelayHttpApiClient(unreachable, client).isHealthy())
        } finally {
            client.close()
        }
    }

    /** A socket can only be dropped, and a reconnect refused, once the relay has let the host in. */
    private suspend fun awaitRelayAdmission(host: RelayHostSession) = awaitCondition("the relay admits the host") { host.transport.state.value.socketWelcomed }

    private companion object {
        /** Past the relay's 64 KiB frame cap, so it can only arrive chunked. */
        const val BULK_ENVELOPE_PAYLOAD_BYTES = 100_000
        const val CAPPED_SENDS = 3
        /** Several of the link's initial reconnect backoffs (250 ms): a still-running loop would have retried. */
        const val LIFETIME_CAP_NO_RECONNECT_WAIT_MILLISECONDS = 1_500L
    }
}

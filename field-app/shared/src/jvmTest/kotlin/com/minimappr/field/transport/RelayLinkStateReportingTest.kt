package com.minimappr.field.transport

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * Every link change reaches the listener once, in order, and no later than
 * the public state. The awkward orders are forced, not waited for.
 */
class RelayLinkStateReportingTest {
    private val relay = InProcessFakeRelayWorker().start()
    private val harness = RelaySessionHarness(relay.baseUrl)

    @AfterTest
    fun tearDown() {
        harness.close()
        relay.close()
    }

    /** The unconfined collector starts the transport on the thread that is just publishing link-up. */
    @Test
    fun aListenerAttachedWhileLinkUpIsPublishedHearsItOnce() = runBlocking {
        harness.openHost()
        val joiner = harness.openJoinerWithoutListener(harness.currentJoinCode())
        val attached = CountDownLatch(1)
        harness.scope.launch(Dispatchers.Unconfined) {
            joiner.transport.state.first { it.linkReady }
            joiner.transport.start(joiner.listener)
            attached.countDown()
        }
        joiner.transport.connect()
        awaitCondition("the listener is attached") { attached.count == 0L }
        // Delivered by the same thread after the event that brought the link up.
        val afterLinkUp = byteArrayOf(5)
        harness.host.transport.send(null, fieldFrameLanEnvelope(harness.hostIdentity.nodeId, null, 1, afterLinkUp), isBulkTraffic = false)
        awaitCondition("an envelope arrives") { joiner.listener.receivedPayloads().contains(afterLinkUp.toList()) }
        assertEquals(listOf(true), joiner.listener.linkStates.toList())
    }

    @Test
    fun theListenerHearsAChangeNoLaterThanTheStateShowsIt() = runBlocking {
        harness.openHost()
        val joiner = harness.joinWithCode(harness.currentJoinCode())
        val shownBeforeToldOf = CopyOnWriteArrayList<Boolean>()
        joiner.listener.onLinkState = { linkUp -> if (joiner.transport.state.value.linkReady == linkUp) shownBeforeToldOf += linkUp }
        relay.dropPeerSocket(joiner.nodeId)
        awaitCondition("the link went down and up again") { joiner.listener.linkStates.toList() == listOf(true, false, true) }
        assertEquals(emptyList(), shownBeforeToldOf.toList())
    }

    /** The link drops while start() is still telling the new listener that it is up. */
    @Test
    fun aDropDuringTheFirstReportIsToldAfterIt() = runBlocking {
        harness.openHost()
        val joiner = harness.openJoinerWithoutListener(harness.currentJoinCode())
        joiner.transport.connect()
        joiner.transport.awaitJoinerAdmission()
        val firstReportBegan = CountDownLatch(1)
        val finishFirstReport = CountDownLatch(1)
        val finishedReports = CopyOnWriteArrayList<Boolean>()
        joiner.listener.onLinkState = { linkUp ->
            if (firstReportBegan.count > 0) {
                firstReportBegan.countDown()
                finishFirstReport.await()
            }
            finishedReports += linkUp
        }
        val starting = launch(Dispatchers.IO) { joiner.transport.start(joiner.listener) }
        awaitCondition("the first report began") { firstReportBegan.count == 0L }
        relay.dropPeerSocket(joiner.nodeId)
        // Only an unordered report could get through here, so a slow machine cannot fail this.
        withTimeoutOrNull(OVERTAKING_REPORT_WAIT_MILLISECONDS) { joiner.transport.state.first { !it.linkReady } }
        finishFirstReport.countDown()
        starting.join()
        awaitCondition("the link went down and up again") { finishedReports.size >= 3 }
        assertEquals(listOf(true, false, true), finishedReports.toList())
    }

    private companion object {
        const val OVERTAKING_REPORT_WAIT_MILLISECONDS = 1_000L
    }
}

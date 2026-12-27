package com.minimappr.field.ui.live

import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldPictureIsland
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.island
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.sceneOf
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * The status line keeps clock health, layout freshness and the last call's
 * result apart, and never claims "ready to locate" (or "pinpointing") from a
 * stale layout, phones in a line or an unsynced clock.
 */
class LiveStatusModelTest {
    private val wideTriangle = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0), node(thirdId, false, 5.0, 8.0, displayName = "Pixel 3a"))

    private fun statusPicture(
        nodes: List<FieldPictureNode> = wideTriangle,
        islands: List<FieldPictureIsland> = listOf(island()),
        calls: List<FieldPictureCall> = emptyList(),
        entities: List<FieldPictureEntity> = emptyList(),
    ): FieldSessionPicture = picture(emptyList(), emptyList(), calls, nodes = nodes, entities = entities, islands = islands)

    private fun headline(picture: FieldSessionPicture, connectedPeerCount: Int = 2, isHost: Boolean = true): String = liveStatusLine(
        FieldSessionStatus(isHost = isHost, picture = picture, transport = FieldLanTransportCounters(connectedPeerCount = connectedPeerCount)), sceneOf(picture), solo = false,
    )

    private fun details(picture: FieldSessionPicture): Map<LiveStatusDetailKind, LiveStatusDetail> =
        liveStatusDetails(FieldSessionStatus(isHost = true, picture = picture), solo = false).associateBy { it.kind }

    private fun assertNoPinpointClaim(picture: FieldSessionPicture) {
        val texts = listOf(headline(picture)) + details(picture).values.map { it.text }
        texts.forEach { assertFalse(it.contains("pinpoint", ignoreCase = true), "no pinpointing claim: $it") }
    }

    @Test
    fun freshWideTriangleWithSyncedClocksIsReadyToLocate() {
        val healthy = statusPicture()
        assertEquals("3 phones placed — ready to locate sounds.", headline(healthy))
        val rows = details(healthy)
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.CLOCKS, "Clocks synced · worst ±20\u00A0µs from the reference phone", FieldStatusTone.OK), rows[LiveStatusDetailKind.CLOCKS])
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, "Layout ranged 5\u00A0s ago", FieldStatusTone.OK), rows[LiveStatusDetailKind.GEOMETRY])
        assertNull(rows[LiveStatusDetailKind.LAST_CALL], "no last-call row before any call")
    }

    @Test
    fun staleLayoutIsReportedAndBlocksReady() {
        val stale = statusPicture(islands = listOf(island(layoutAgeS = 400.0)))
        assertEquals("3 phones placed — not ready to locate sounds.", headline(stale))
        val geometry = details(stale).getValue(LiveStatusDetailKind.GEOMETRY)
        assertEquals("Layout ranged 6\u00A0min ago: out of date, waiting for a new chirp round", geometry.text)
        assertEquals(FieldStatusTone.WARNING, geometry.tone)
        assertNoPinpointClaim(stale)
        val neverRanged = statusPicture(islands = listOf(island(layoutAgeS = null)))
        assertEquals("Phone layout not ranged yet", details(neverRanged).getValue(LiveStatusDetailKind.GEOMETRY).text)
        assertEquals("3 phones placed — not ready to locate sounds.", headline(neverRanged))
    }

    @Test
    fun collinearThreePhonesNameTheMiddlePhoneToMove() {
        val trail = listOf(
            node(selfId, true, 0.0, 0.0),
            node(partnerId, false, 20.0, 0.4, displayName = "Ana's phone"),
            node(thirdId, false, 10.0, 0.1, displayName = "Pixel 3a"),
        )
        val inALine = statusPicture(nodes = trail)
        assertEquals("3 phones placed — not ready to locate sounds.", headline(inALine))
        val geometry = details(inALine).getValue(LiveStatusDetailKind.GEOMETRY)
        assertEquals("Phones nearly in a line: move Pixel 3a a few steps sideways, off the line", geometry.text)
        assertEquals(FieldStatusTone.WARNING, geometry.tone)
        assertNoPinpointClaim(inALine)

        val selfInTheMiddle = statusPicture(
            nodes = listOf(node(selfId, true, 10.0, 0.1), node(partnerId, false, 0.0, 0.0), node(thirdId, false, 20.0, 0.4)),
        )
        assertEquals("Phones nearly in a line: move this phone a few steps sideways, off the line", details(selfInTheMiddle).getValue(LiveStatusDetailKind.GEOMETRY).text)

        // 3 m off a 100 m trail is still a line; a compact 2 m triangle is not.
        val longTrail = statusPicture(nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 100.0, 0.0), node(thirdId, false, 50.0, 3.0)))
        assertTrue(details(longTrail).getValue(LiveStatusDetailKind.GEOMETRY).text.startsWith("Phones nearly in a line"))
        val compact = statusPicture(nodes = listOf(node(selfId, true, 1.0, 1.0), node(partnerId, false, 1.0, 3.0), node(thirdId, false, 2.0, 2.0)))
        assertEquals("3 phones placed — ready to locate sounds.", headline(compact))
    }

    @Test
    fun twoPlacedPhonesSayAThirdIsNeededForAFix() {
        val pair = statusPicture(nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 1.5, 0.0)))
        assertEquals("2 phones placed — showing directions. Add a third to locate sounds.", headline(pair))
        assertEquals(
            "Layout ranged 5\u00A0s ago · 2 phones give directions; a third is needed for a fix",
            details(pair).getValue(LiveStatusDetailKind.GEOMETRY).text,
        )
    }

    /** The layout keeps a phone that has left; the bar above counts only connected ones. */
    @Test
    fun phonesThatLeftAreNotCountedAsPlaced() {
        val pair = statusPicture(nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 1.5, 0.0)))
        assertEquals("Listening. Waiting for phones to join.", headline(pair, connectedPeerCount = 0))
        assertEquals("Listening. Connecting to the host…", headline(pair, connectedPeerCount = 0, isHost = false))
        assertEquals("2 phones placed — showing directions. Add a third to locate sounds.", headline(statusPicture(), connectedPeerCount = 1), "one of three left")
        // A joiner is connected to its host only, so it cannot tell who else is there.
        assertEquals("3 phones placed — ready to locate sounds.", headline(statusPicture(), connectedPeerCount = 1, isHost = false))
        val unplaced = statusPicture(nodes = listOf(node(selfId, true, null), node(partnerId, false, null), node(thirdId, false, null)))
        assertEquals("Listening. Syncing with 1 other phone…", headline(unplaced, connectedPeerCount = 1))
    }

    /** A web page that joined by code: nothing is ever synced or shared with it. */
    @Test
    fun aConnectedBrowserIsNamedAndNeverCountedAsAPhone() {
        fun hosting(phones: Int, browsers: Int) = FieldSessionStatus(
            isHost = true, picture = statusPicture(nodes = listOf(node(selfId, true, null))),
            transport = FieldLanTransportCounters(connectedPeerCount = phones, connectedBrowserCount = browsers),
        )
        fun line(session: FieldSessionStatus) = liveStatusLine(session, sceneOf(session.picture!!), solo = false)
        fun chips(session: FieldSessionStatus) = liveProblemChips(session, classifier = null, solo = false)
        fun count(session: FieldSessionStatus) = liveStatusBarModel(FieldServiceStatus(mode = FieldServiceMode.SESSION, session = session)).phonesText

        val browserOnly = hosting(phones = 0, browsers = 1)
        assertEquals("1 browser connected", count(browserOnly))
        assertEquals("Listening. Waiting for phones to join.", line(browserOnly))
        assertEquals(listOf("A browser is connected. No sounds are shared with it"), chips(browserOnly).map { it.label })

        val both = hosting(phones = 1, browsers = 2)
        assertEquals("1 phone and 2 browsers connected", count(both))
        assertEquals("Listening. Syncing with 1 other phone…", line(both))
        assertEquals(listOf(LiveProblemKind.BROWSER_CONNECTED), chips(both).map { it.kind })
        assertEquals("2 phones connected", count(hosting(phones = 2, browsers = 0)))
    }

    @Test
    fun unsyncedClockIsNamedAndBlocksReady() {
        val nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0, clockSynced = false), node(thirdId, false, 5.0, 8.0, displayName = "Pixel 3a"))
        val unsynced = statusPicture(nodes = nodes)
        assertEquals("3 phones placed — not ready to locate sounds.", headline(unsynced))
        val clocks = details(unsynced).getValue(LiveStatusDetailKind.CLOCKS)
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.CLOCKS, "Clock not synced: SM-A037F", FieldStatusTone.WARNING), clocks)
        val header = liveHeaderPhones(unsynced, sceneOf(unsynced), solo = false)
        assertEquals(listOf(true, false, true), header.map { it.isSynced }, "a placed phone with a dropped clock shows not synced")
        assertNoPinpointClaim(unsynced)

        val looseNodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0, clockOffsetSigmaS = 2e-3), node(thirdId, false, 5.0, 8.0))
        val loose = details(statusPicture(nodes = looseNodes)).getValue(LiveStatusDetailKind.CLOCKS)
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.CLOCKS, "Clocks loosely synced · worst ±2.0\u00A0ms from the reference phone", FieldStatusTone.WARNING), loose)
    }

    @Test
    fun lastCallShowsItsOwnResult() {
        fun lastCallRow(calls: List<FieldPictureCall>, entities: List<FieldPictureEntity> = emptyList()) =
            details(statusPicture(calls = calls, entities = entities)).getValue(LiveStatusDetailKind.LAST_CALL)
        val onsetNs = 88 * SECOND_NS
        val heard = call(2u, onsetNs, 0.7f, listOf(selfId, partnerId))

        val located = lastCallRow(listOf(heard.copy(birdEntityId = 5u, birdEntityIds = listOf(5u))), listOf(entity(5u, 3.0, 4.0, positionCallId = 2u)))
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.LAST_CALL, "Last call 12\u00A0s ago: located", FieldStatusTone.OK), located)

        val bearing = lastCallRow(listOf(heard.copy(coupleBearingCallId = 2u)))
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.LAST_CALL, "Last call 12\u00A0s ago: direction only", FieldStatusTone.NEUTRAL), bearing)
        val fan = lastCallRow(listOf(heard.copy(birdEntityIds = listOf(6u))), listOf(entity(6u, null, null, bearingFrom = selfId, azimuthRad = 0.5, positionCallId = 2u)))
        val heardAgain = lastCallRow(listOf(heard.copy(birdEntityIds = listOf(5u))), listOf(entity(5u, 3.0, 4.0, positionCallId = 1u)))
        assertEquals("Last call 12\u00A0s ago: heard only", heardAgain.text, "an earlier call located the bird")
        assertEquals("Last call 12\u00A0s ago: direction only", fan.text)

        assertEquals("Last call 12\u00A0s ago: heard only", lastCallRow(listOf(heard)).text)
        assertEquals("Last call 12\u00A0s ago: heard only (score too low to locate)", lastCallRow(listOf(heard.copy(localizable = false))).text)
        assertEquals("Last call: heard only", lastCallRow(listOf(heard.copy(onsetSessionTimeNs = null))).text, "no age without an onset time")

        // Calls are oldest first: an earlier located call does not speak for the newest one.
        val newestHeardOnly = lastCallRow(
            listOf(heard.copy(callId = 1u, birdEntityId = 5u, birdEntityIds = listOf(5u)), call(3u, 95 * SECOND_NS, 0.6f, listOf(selfId))),
            listOf(entity(5u, 3.0, 4.0)),
        )
        assertEquals("Last call 5\u00A0s ago: heard only", newestHeardOnly.text)
    }

    @Test
    fun unplacedOrDepartedMembersDoNotHoldTheFix() {
        // Members are never dropped from the picture: an unplaced joiner (or a phone that left) with no clock.
        val withStragglers = statusPicture(nodes = wideTriangle + node(40u, false, null, clockSynced = false) + node(50u, false, null, clockSynced = false))
        assertEquals("3 phones placed — ready to locate sounds.", headline(withStragglers))
        assertEquals(FieldStatusTone.OK, details(withStragglers).getValue(LiveStatusDetailKind.CLOCKS).tone)
    }

    @Test
    fun nonFiniteLayoutPositionIsNotPlaced() {
        val withNaN = statusPicture(nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0), node(thirdId, false, Double.NaN, 8.0)))
        assertEquals("Layout ranged 5\u00A0s ago · 2 phones give directions; a third is needed for a fix", details(withNaN).getValue(LiveStatusDetailKind.GEOMETRY).text)
        // Only the status rows: the scene builder (package 11) rejects a NaN position on its own.
        assertFalse(withNaN.geometryState(LiveStatusConfiguration()) is LiveGeometryState.Usable)
    }

    @Test
    fun thisPhoneNotPlacedWhileOthersAreSaysSo() {
        val joinedLate = statusPicture(nodes = listOf(node(selfId, true, null), node(partnerId, false, 10.0, 0.0), node(thirdId, false, 5.0, 8.0)))
        val geometry = details(joinedLate).getValue(LiveStatusDetailKind.GEOMETRY)
        assertEquals(LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, "This phone is not placed yet: waiting for a chirp round", FieldStatusTone.WARNING), geometry)
        assertEquals("Clock not synced: this phone", details(joinedLate).getValue(LiveStatusDetailKind.CLOCKS).text)
    }

    @Test
    fun lastCallIsTheLatestOnsetAndWeakCallsAreNotLocated() {
        fun lastCallText(calls: List<FieldPictureCall>, entities: List<FieldPictureEntity> = emptyList()) =
            details(statusPicture(calls = calls, entities = entities)).getValue(LiveStatusDetailKind.LAST_CALL).text
        // First-heard order puts the later-onset call first (a slow phone's window arrived late).
        val later = call(1u, 95 * SECOND_NS, 0.7f, listOf(selfId), bearingCallId = 1u)
        val earlier = call(2u, 80 * SECOND_NS, 0.7f, listOf(selfId))
        assertEquals("Last call 5\u00A0s ago: direction only", lastCallText(listOf(later, earlier)))
        val weakReHear = call(3u, 90 * SECOND_NS, 0.3f, listOf(selfId), birdEntityIds = listOf(5u)).copy(localizable = false)
        assertEquals("Last call 10\u00A0s ago: heard only (score too low to locate)", lastCallText(listOf(weakReHear), listOf(entity(5u, 3.0, 4.0))))
    }

    @Test
    fun soloAndStartingSessionHaveNoDetailRows() {
        assertTrue(liveStatusDetails(null, solo = false).isEmpty())
        assertTrue(liveStatusDetails(FieldSessionStatus(isHost = true, picture = statusPicture()), solo = true).isEmpty())
        val alone = statusPicture(nodes = listOf(node(selfId, true, null)))
        assertEquals(emptyList(), details(alone).keys.toList(), "no clock or layout row before a partner joins")
    }

    @Test
    fun aReachedRelayCapIsATransportRowEvenBeforeAPicture() {
        val capped = FieldSessionStatus(isHost = true, relaySessionCapReached = true)
        val row = liveStatusDetails(capped, solo = false).single()
        assertEquals(LiveStatusDetailKind.TRANSPORT, row.kind)
        assertEquals(LiveUserFacingText.RELAY_SESSION_CAP_REACHED, row.text)
        assertEquals(LiveStatusDetailKind.TRANSPORT, liveStatusDetails(capped.copy(picture = statusPicture()), solo = false).first().kind)
    }
}

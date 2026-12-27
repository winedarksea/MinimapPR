package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.cardsOf
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.peer
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.robinId
import com.minimappr.field.ui.live.LiveTestPictures.sceneOf
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.syncStatus
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The metres-only scene for 1 / 2 / 3 phones, the position uncertainty gate, and species card "where". */
class LiveSceneModelTest {
    private val tolerance = 1e-9
    private val fourthId = 40u

    private fun assertPoint(expected: LiveScenePoint, actual: LiveScenePoint, message: String = "") {
        assertEquals(expected.xM, actual.xM, tolerance, "x $message")
        assertEquals(expected.yM, actual.yM, tolerance, "y $message")
    }

    /**
     * Self at ENU (1, 1), partner due north at (1, 3), a third phone at (2, 2)
     * and a fourth member not in the layout yet. The scene turns self → partner
     * onto +x: partner (2, 0), third (1, −1).
     */
    private fun triangle(entities: List<FieldPictureEntity>, calls: List<FieldPictureCall> = emptyList(), bearings: List<FieldPictureCoupleBearing> = emptyList()) =
        picture(
            bearings, emptyList(), calls,
            nodes = listOf(node(selfId, true, 1.0, 1.0), node(partnerId, false, 1.0, 3.0), node(thirdId, false, 2.0, 2.0), node(fourthId, false, null)),
            entities = entities,
        )

    @Test
    fun onePhoneShowsHeardNearbyRingsAroundItself() {
        val solo = FieldSessionPicture(
            100 * SECOND_NS, selfId, selfId, 0u, listOf(node(selfId, true, null)), emptyList(), emptyList(), emptyList(),
            listOf(call(1u, 95 * SECOND_NS, 0.7f, listOf(selfId))),
        )
        val scene = sceneOf(solo)
        assertEquals(LiveSceneFrameKind.SINGLE_PHONE, scene.frameKind)
        assertEquals(1, scene.syncedPhoneCount)
        assertEquals(listOf(LiveSceneHeardNearby(LiveShapeId.Call(1u), LiveSoundKey.Species(robinId), selfId, 5.0, 0)), scene.heardNearby)
        assertTrue(scene.directions.isEmpty() && scene.positions.isEmpty())
        assertEquals("heard by this phone · 5\u00A0s ago", cardsOf(solo, scene).single().locations.single().text())
    }

    @Test
    fun twoPhonesWithoutALayoutGetASynthesizedPairWithMirroredRays() {
        // This phone is node B here: the pair axis A → B points at the origin (−x).
        val p = picture(listOf(bearing(0.6, partnerId, null)), emptyList(), nodes = listOf(node(selfId, false, null), node(partnerId, true, null)))
            .copy(ownNodeId = partnerId)
        val scene = sceneOf(p)
        assertEquals(LiveSceneFrameKind.SYNTHESIZED_PAIR, scene.frameKind)
        assertPoint(LiveScenePoint(0.0, 0.0), scene.phones.single { it.isSelf }.position)
        assertPoint(LiveScenePoint(1.5, 0.0), scene.phones.single { !it.isSelf }.position)
        val direction = scene.directions.single()
        assertPoint(LiveScenePoint(0.75, 0.0), direction.apex, "apex at the pair midpoint")
        assertEquals(listOf(PI + 0.6, PI - 0.6), direction.rayAnglesRad)
        assertEquals(listOf(selfId, partnerId), direction.measuredByNodeIds)
        // The near-field branch and its mirror are reflections of each other across the pair line (y = 0 here).
        val (branch, mirror) = direction.nearFieldCurves
        branch.zip(mirror).forEach { (point, reflected) -> assertPoint(LiveScenePoint(point.xM, -point.yM), reflected) }
        assertPoint(LiveScenePoint(-0.25, -1.0), branch.first(), "couple (1, 1) → scene")
        assertTrue(liveSceneHints(scene).any { it.contains("drawn on both sides") })
    }

    @Test
    fun hostPairWithoutBearingsUsesTheLivePeerRange() {
        val unlaid = picture(emptyList(), emptyList(), nodes = listOf(node(selfId, true, null), node(partnerId, false, null)))
        val scene = sceneOf(unlaid, sync = syncStatus(peers = listOf(peer(partnerId, 2.0))))
        assertEquals(LiveSceneFrameKind.SYNTHESIZED_PAIR, scene.frameKind)
        assertPoint(LiveScenePoint(2.0, 0.0), scene.phones.single { it.nodeId == partnerId }.position)
        val unranged = sceneOf(unlaid, sync = syncStatus(peers = listOf(peer(partnerId, null))))
        assertEquals(LiveSceneFrameKind.SINGLE_PHONE, unranged.frameKind)
        val session = FieldSessionStatus(transport = FieldLanTransportCounters(connectedPeerCount = 1), isHost = false, picture = unlaid)
        assertEquals("Listening. Syncing with 1 other phone…", liveStatusLine(session, unranged, solo = false))
        assertEquals(listOf(true, false), liveHeaderPhones(unlaid, unranged, solo = false).map { it.isSelf })
        assertEquals(listOf(false, false), liveHeaderPhones(unlaid, unranged, solo = false).map { it.isSynced }, "nobody synced yet")
    }

    @Test
    fun threePhonesUseTheSolvedLayoutTurnedOntoThisPhone() {
        val scene = sceneOf(triangle(emptyList()))
        assertEquals(LiveSceneFrameKind.SOLVED_LAYOUT, scene.frameKind)
        assertEquals(3, scene.syncedPhoneCount, "the fourth member has no layout position")
        assertPoint(LiveScenePoint(0.0, 0.0), scene.phones.single { it.nodeId == selfId }.position)
        assertPoint(LiveScenePoint(2.0, 0.0), scene.phones.single { it.nodeId == partnerId }.position)
        assertPoint(LiveScenePoint(1.0, -1.0), scene.phones.single { it.nodeId == thirdId }.position)
        val session = FieldSessionStatus(transport = FieldLanTransportCounters(connectedPeerCount = 3), isHost = true, picture = triangle(emptyList()))
        assertEquals("3 phones placed — ready to locate sounds.", liveStatusLine(session, scene, solo = false), "the unplaced fourth member does not hold the fix")
        val header = liveHeaderPhones(triangle(emptyList()), scene, solo = false)
        assertEquals(listOf(selfId, partnerId, thirdId, fourthId), header.map { it.nodeId })
        assertEquals(listOf(true, true, true, false), header.map { it.isSynced })
    }

    @Test
    fun aPositionIsDrawnOnlyUnderTheUncertaintyLimit() {
        // Robin located at ENU (2, 3) → scene (2, −1), also measured as a fan from this phone due layout-north.
        val robin = entity(1u, east = 2.0, north = 3.0, bearingFrom = selfId, azimuthRad = 0.0, bearingSigmaRad = 0.1)
        val p = triangle(listOf(robin), calls = listOf(call(1u, 95 * SECOND_NS, 0.8f, listOf(thirdId), birdEntityIds = listOf(1u))))
        val limit = LiveTestPictures.screenConfiguration.positionMaximumRelativeHorizontalOneSigmaRadiusMeters

        val located = sceneOf(p, uncertainty = { limit / 3 })
        val position = located.positions.single()
        assertPoint(LiveScenePoint(2.0, -1.0), position.position)
        assertEquals(limit / 3, position.relativeHorizontalSigmaMeters)
        assertTrue(located.directions.isEmpty(), "a drawn position replaces its direction")

        val tooUncertain = sceneOf(p, uncertainty = { limit * 2 })
        assertTrue(tooUncertain.positions.isEmpty())
        val fan = tooUncertain.directions.single()
        assertEquals(listOf(selfId), fan.measuredByNodeIds)
        assertEquals(0.0, fan.rayAnglesRad.single(), tolerance, "layout north is the partner's direction, which the scene puts on +x")

        val unknown = sceneOf(p.copy(entities = listOf(robin.copy(bearingFromNodeId = null, bearingAzimuthRad = null))))
        assertTrue(unknown.positions.isEmpty(), "no uncertainty in the picture means not drawn as a position")
        assertTrue(unknown.directions.isEmpty())
        assertEquals(listOf(LiveSceneHeardNearby(LiveShapeId.Call(1u), LiveSoundKey.Species(robinId), thirdId, 5.0, 0)), unknown.heardNearby)
    }

    @Test
    fun positionedSoundsDropTheirPairDirectionsAndWidenTheView() {
        val robin = entity(1u, east = 1.0, north = 31.0)
        val bearings = listOf(bearing(0.5, partnerId, null, callId = 1u, birdEntityId = 1u), bearing(0.7, partnerId, null, label = wrenId, callId = 2u, birdEntityId = null))
        val scene = sceneOf(triangle(listOf(robin), bearings = bearings), uncertainty = { 2.0 })
        assertEquals(listOf(LiveSoundKey.Species(wrenId)), scene.directions.map { it.soundKey }, "the robin is drawn as a position, not as rays")
        // Phones span x 0..2 around centre x 1; the robin at scene (30, 0) with σ 2 m.
        assertEquals((29.0 + 2.0) * LiveTestPictures.screenConfiguration.sceneEntityExtentMarginFactor, scene.viewHalfExtentMeters, tolerance)
    }

    @Test
    fun speciesCardsSayWhereFromTheBestTheSceneDrew() {
        val robin = entity(1u, east = 2.2, north = 3.0, positionCallId = 2u)
        val calls = listOf(
            call(1u, 90 * SECOND_NS, 0.6f, listOf(selfId), label = wrenId, bearingCallId = 1u),
            call(2u, 95 * SECOND_NS, 0.82f, listOf(partnerId, thirdId), birdEntityIds = listOf(1u)),
        )
        val p = triangle(listOf(robin), calls = calls, bearings = listOf(bearing(40 * PI / 180, partnerId, 90 * SECOND_NS, label = wrenId, callId = 1u)))
        val scene = sceneOf(p, uncertainty = { 1.0 })
        val cards = cardsOf(p, scene)
        assertEquals(listOf("American Robin", "House Wren"), cards.map { it.commonName })
        val robinCard = cards.first()
        // Scene (2, −1.2): the third phone (1, −1) is 1.02 m away, the partner (2, 0) 1.2 m.
        assertEquals("about 1.0\u00A0m from Pixel 3a (±1.0\u00A0m) · time unknown", robinCard.locations.single().detailText())
        assertEquals("0.82", robinCard.confidenceText())
        assertEquals("1 call", robinCard.callCountText())
        assertEquals("5\u00A0s ago", robinCard.lastHeardText())
        // The fourth phone is an SM-A037F too.
        assertEquals("nearer SM-A037F (1) than this one, either side of the line (40° off the line, ±3°) · 10\u00A0s ago", cards.last().locations.single().detailText())
        assertEquals("heard by SM-A037F, Pixel 3a", LiveSoundWhere.HeardNearby(listOf("SM-A037F", "Pixel 3a")).text())
    }

    @Test
    fun inviteCardWordsTheCountdownAndWrongAttempts() {
        assertEquals("Expires in 2:05", joinCodeCountdownText(expiresAtUnixMs = 135_000, nowUnixMs = 10_000))
        assertEquals("Expires in 0:09", joinCodeCountdownText(expiresAtUnixMs = 19_500, nowUnixMs = 10_000))
        assertEquals("Code expired", joinCodeCountdownText(expiresAtUnixMs = 10_000, nowUnixMs = 10_000))
        assertEquals(null, joinCodeFailedAttemptsText(0, 5))
        assertEquals("2 of 5 wrong attempts", joinCodeFailedAttemptsText(2, 5))
    }

    @Test
    fun projectionCentresTheViewAndFlipsY() {
        val scene = sceneOf(triangle(emptyList()))
        val projection = liveSceneProjection(scene, canvasWidthPx = 1000f, canvasHeightPx = 600f, marginFraction = 0.1f)
        assertEquals((600f * 0.8f / (2 * scene.viewHalfExtentMeters)).toFloat(), projection.pixelsPerMeter, 1e-3f)
        assertEquals(LiveCanvasPoint(500f, 300f), projection.toCanvas(scene.viewCenter))
        val upAndRight = projection.toCanvas(LiveScenePoint(scene.viewCenter.xM + 1, scene.viewCenter.yM + 1))
        assertEquals(500f + projection.pixelsPerMeter, upAndRight.xPx, 1e-3f)
        assertEquals(300f - projection.pixelsPerMeter, upAndRight.yPx, 1e-3f)
        assertEquals("2\u00A0m", scaleBarText(2.0))
        assertEquals("0.5\u00A0m", scaleBarText(0.5))
    }
}

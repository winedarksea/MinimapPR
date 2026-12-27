package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldPictureIsland
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.cardsOf
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.island
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.robinId
import com.minimappr.field.ui.live.LiveTestPictures.sceneOf
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Shapes keyed by bird entity and call (never by species), the relative-1σ position gate, and the mirror hint. */
class LiveSceneIdentityTest {
    /** A session member the layout has not placed: its calls cannot be drawn as rings. */
    private val unplacedId = 40u

    private fun triangle(
        entities: List<FieldPictureEntity>,
        calls: List<FieldPictureCall> = emptyList(),
        islands: List<FieldPictureIsland> = listOf(island()),
        bearings: List<FieldPictureCoupleBearing> = emptyList(),
    ) =
        picture(
            bearings, emptyList(), calls,
            nodes = listOf(node(selfId, true, 1.0, 1.0), node(partnerId, false, 1.0, 3.0), node(thirdId, false, 2.0, 2.0)),
            entities = entities,
            islands = islands,
        )

    /**
     * The reviewer's case: robin 1 pinned, robin 2 with only a bearing fan,
     * and a third recent robin call no bird was tracked for. Three shapes,
     * one species card listing all three, each with its own time.
     */
    @Test
    fun threeRobinsAreThreeShapesAndOneCardListsThemAll() {
        val pinned = entity(1u, east = 2.0, north = 3.0, lastHeardS = 3.0, relativeSigmaM = 0.8, lastHeardSessionNs = 90 * SECOND_NS, positionCallId = 2u)
        val bearingOnly = entity(
            2u, east = null, north = null, lastHeardS = 2.0, bearingFrom = selfId, azimuthRad = 0.0, bearingSigmaRad = 0.1,
            lastHeardSessionNs = 80 * SECOND_NS, positionCallId = 1u,
        )
        val calls = listOf(
            call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId), birdEntityIds = listOf(2u)),
            call(2u, 90 * SECOND_NS, 0.8f, listOf(selfId, partnerId), birdEntityIds = listOf(1u)),
            call(3u, 97 * SECOND_NS, 0.6f, listOf(thirdId)),
        )
        val p = triangle(listOf(pinned, bearingOnly), calls)
        val scene = sceneOf(p)

        assertEquals(listOf<LiveShapeId>(LiveShapeId.BirdEntity(1u)), scene.positions.map { it.shapeId })
        assertEquals(listOf<LiveShapeId>(LiveShapeId.BirdEntity(2u)), scene.directions.map { it.shapeId })
        assertEquals(listOf(LiveShapeId.Call(3u)), scene.heardNearby.map { it.shapeId }.distinct())
        assertEquals(listOf(thirdId), scene.heardNearby.map { it.nodeId }, "the unlocated call rings the phone that heard it, not the pinned robin's phones")
        val robinKey = LiveSoundKey.Species(robinId)
        assertTrue((scene.positions.map { it.soundKey } + scene.directions.map { it.soundKey } + scene.heardNearby.map { it.soundKey }).all { it == robinKey })

        val robinCard = cardsOf(p, scene).single()
        assertEquals(robinKey, robinCard.soundKey, "tapping the card highlights every robin shape")
        assertEquals(3, robinCard.callCount)
        assertEquals(
            listOf(LiveShapeId.Call(3u), LiveShapeId.BirdEntity(1u), LiveShapeId.BirdEntity(2u)),
            robinCard.locations.map { it.shapeId },
            "newest first",
        )
        assertEquals(listOf(3.0, 10.0, 20.0), robinCard.locations.map { it.ageSeconds })
        val (unlocated, pinnedLine, fanLine) = robinCard.locations.map { it.detailText() }
        assertEquals("heard by Pixel 3a · 3\u00A0s ago", unlocated)
        assertTrue(pinnedLine.startsWith("about ") && pinnedLine.contains("(±0.8\u00A0m)") && pinnedLine.endsWith("· 10\u00A0s ago"), pinnedLine)
        assertEquals("in the direction drawn from this phone (±6°) · 20\u00A0s ago", fanLine)
    }

    @Test
    fun aContourRadiusAloneDoesNotPinAPosition() {
        // 2.465σ contour radius (with anchor error) well under the 1σ limit, but no relative σ: not pinned.
        val limitM = LiveTestPictures.screenConfiguration.positionMaximumRelativeHorizontalOneSigmaRadiusMeters
        val contourOnly = entity(1u, east = 2.0, north = 3.0, contourRadiusM = limitM / 4)
        assertTrue(sceneOf(triangle(listOf(contourOnly))).positions.isEmpty())
        // A large contour (GNSS anchor error) does not hide a tight relative fix.
        val tightRelative = entity(1u, east = 2.0, north = 3.0, contourRadiusM = limitM * 10, relativeSigmaM = limitM / 2)
        assertEquals(limitM / 2, sceneOf(triangle(listOf(tightRelative))).positions.single().relativeHorizontalSigmaMeters)
        val looseRelative = entity(1u, east = 2.0, north = 3.0, relativeSigmaM = limitM * 1.5)
        assertTrue(sceneOf(triangle(listOf(looseRelative))).positions.isEmpty())
    }

    @Test
    fun anUnresolvedMirrorIsSurfacedOnASolvedLayout() {
        val unresolved = sceneOf(triangle(emptyList(), islands = listOf(island(mirrorResolved = false))))
        assertTrue(unresolved.layoutMayBeMirrored)
        assertTrue(LAYOUT_MAY_BE_MIRRORED_HINT in liveSceneHints(unresolved))

        val resolved = sceneOf(triangle(emptyList()))
        assertFalse(resolved.layoutMayBeMirrored)
        assertFalse(LAYOUT_MAY_BE_MIRRORED_HINT in liveSceneHints(resolved))
        assertFalse(sceneOf(triangle(emptyList(), islands = listOf(island(mirrorResolved = false, chiralityLocked = true)))).layoutMayBeMirrored)
        assertTrue(sceneOf(triangle(emptyList(), islands = emptyList())).layoutMayBeMirrored, "an island the picture does not describe is not known to be settled")
    }

    @Test
    fun aBirdFedBySeveralCallsIsRingedOnceEvenWhenNotItsFirstBird() {
        // C1 (newest) fed birds 5 and 6, C2 (older) fed bird 6 only; neither bird is drawn.
        val calls = listOf(
            call(2u, 90 * SECOND_NS, 0.6f, listOf(thirdId), birdEntityIds = listOf(6u)),
            call(1u, 95 * SECOND_NS, 0.7f, listOf(partnerId), birdEntityIds = listOf(5u, 6u)),
        )
        val p = triangle(emptyList(), calls)
        val scene = sceneOf(p)
        assertEquals(listOf(LiveShapeId.Call(1u)), scene.heardNearby.map { it.shapeId }.distinct())
        assertEquals(listOf<LiveShapeId?>(LiveShapeId.Call(1u)), cardsOf(p, scene).single().locations.map { it.shapeId })
    }

    @Test
    fun aPairBearingFollowsItsCallsCurrentBirdsNotTheBirdLoggedWithIt() {
        // Bearing logged with bird 7; a perched-hop revert later moved its call to bird 9, which has its own fan.
        val fanned = entity(9u, east = null, north = null, bearingFrom = selfId, azimuthRad = 0.0, bearingSigmaRad = 0.1)
        val reattributed = listOf(call(4u, 95 * SECOND_NS, 0.7f, listOf(selfId, partnerId), bearingCallId = 4u, birdEntityIds = listOf(9u)))
        val scene = sceneOf(triangle(listOf(fanned), reattributed, bearings = listOf(bearing(0.5, partnerId, 95 * SECOND_NS, callId = 4u, birdEntityId = 7u))))
        assertEquals(listOf<LiveShapeId>(LiveShapeId.BirdEntity(9u)), scene.directions.map { it.shapeId }, "bird 9's fan stands for the call; no second shape")
        assertTrue(scene.heardNearby.isEmpty())

        // The reverse: logged with drawn bird 9, now fed undrawn bird 7 only: the pair is drawn.
        val movedAway = listOf(call(4u, 95 * SECOND_NS, 0.7f, listOf(selfId, partnerId), bearingCallId = 4u, birdEntityIds = listOf(7u)))
        val pairScene = sceneOf(triangle(listOf(fanned), movedAway, bearings = listOf(bearing(0.5, partnerId, 95 * SECOND_NS, callId = 4u, birdEntityId = 9u))))
        assertEquals(listOf(LiveShapeId.BirdEntity(9u), LiveShapeId.Call(4u)), pairScene.directions.map { it.shapeId })
    }

    @Test
    fun callsOnlyUnplacedPhonesHeardDoNotUseUpTheRingCap() {
        val cap = LiveTestPictures.screenConfiguration.sceneMaximumHeardNearbyCount
        val unplacedCalls = (1..cap).map { index -> call((10 + index).toULong(), (90L + index) * SECOND_NS, 0.6f, listOf(unplacedId)) }
        val calls = listOf(call(1u, 80 * SECOND_NS, 0.6f, listOf(thirdId))) + unplacedCalls
        val p = triangle(emptyList(), calls).let { it.copy(nodes = it.nodes + node(unplacedId, false, null)) }
        assertEquals(listOf(LiveShapeId.Call(1u)), sceneOf(p).heardNearby.map { it.shapeId })
    }

    /** The phone alone, or phones without a direction: that they heard it again is no other place. */
    @Test
    fun callsThatWereOnlyHeardAreNotCountedAsMorePlaces() {
        val heardThrice = (1u..3u).map { call(it.toULong(), (90L + it.toLong()) * SECOND_NS, 0.6f, listOf(selfId)) }
        val alone = triangle(emptyList(), heardThrice)
        assertEquals("heard by this phone", cardsOf(alone, sceneOf(alone)).single().newestPlaceText())
    }

    @Test
    fun theUndrawnFallbackLineClaimsNoShapeAndNamesOnlyPlacedPhones() {
        val p = triangle(emptyList(), listOf(call(1u, 95 * SECOND_NS, 0.6f, listOf(unplacedId)))).let { it.copy(nodes = it.nodes + node(unplacedId, false, null)) }
        val scene = sceneOf(p)
        assertTrue(scene.heardNearby.isEmpty())
        val fallback = cardsOf(p, scene).single().locations.single()
        assertEquals(null, fallback.shapeId)
        assertEquals("heard nearby · 5\u00A0s ago", fallback.text())
    }

    @Test
    fun nonFiniteCoordinatesAreUnplacedNotACrash() {
        // A NaN layout coordinate on a member: that phone is unplaced; the rest of the frame still draws.
        val nanPhone = triangle(emptyList()).let { it.copy(nodes = it.nodes + node(unplacedId, false, Double.NaN, 0.0)) }
        val scene = sceneOf(nanPhone)
        assertEquals(LiveSceneFrameKind.SOLVED_LAYOUT, scene.frameKind)
        assertEquals(listOf(selfId, partnerId, thirdId), scene.phones.map { it.nodeId })
        assertTrue(scene.viewHalfExtentMeters.isFinite())
        // A NaN north on this phone: no solved layout to draw in (falls to a pair or this phone alone).
        val nanSelf = triangle(emptyList()).let { p -> p.copy(nodes = p.nodes.map { if (it.nodeId == selfId) it.copy(northM = Double.NaN) else it }) }
        assertTrue(sceneOf(nanSelf).viewHalfExtentMeters.isFinite())
        // Entities with NaN position, σ or azimuth are neither pinned nor fanned.
        val entities = listOf(
            entity(1u, east = Double.NaN, north = 3.0, relativeSigmaM = 0.5),
            entity(2u, east = 2.0, north = 3.0, relativeSigmaM = Double.NaN),
            entity(3u, east = null, north = null, bearingFrom = selfId, azimuthRad = Double.NaN, bearingSigmaRad = 0.1),
        )
        val entityScene = sceneOf(triangle(entities))
        assertTrue(entityScene.positions.isEmpty())
        assertTrue(entityScene.directions.isEmpty())
    }
}

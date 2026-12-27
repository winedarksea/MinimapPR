package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Where the headline says its call was: only what this call's own evidence supports. */
class LiveHeadlineLocationTest {
    private val triangle = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0), node(thirdId, false, 5.0, 8.0, displayName = "Pixel 3a"))
    private val robin = entity(5u, 3.0, 4.0, relativeSigmaM = 1.0, lastHeardSessionNs = 95 * SECOND_NS, positionCallId = 1u)

    private fun modelOf(picture: FieldSessionPicture, state: FieldCaptureServiceState = FieldCaptureServiceState.RUNNING, failure: String? = null) = liveScreenModel(
        FieldServiceStatus(
            serviceState = state, mode = FieldServiceMode.SESSION, speciesNames = LiveTestPictures.names,
            session = FieldSessionStatus(
                isHost = true, picture = picture, callCaptureTimesNs = picture.callCaptureTimesNs(), failure = failure,
                transport = FieldLanTransportCounters(connectedPeerCount = 2),
            ),
        ),
        LiveTestPictures.liveViewConfiguration, LiveTestPictures.screenConfiguration, LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    )

    private fun modelOf(calls: List<FieldPictureCall>, bird: FieldPictureEntity) =
        modelOf(picture(emptyList(), emptyList(), calls, nodes = triangle, entities = listOf(bird)))

    private fun whereOf(call: FieldPictureCall): String? = modelOf(listOf(call), robin).headlineWhere?.text()

    @Test
    fun aLocatedCallSaysHowFarFromTheNearestPhone() {
        assertEquals("about 4.5\u00A0m from Pixel 3a, toward this phone", whereOf(call(1u, 95 * SECOND_NS, 0.9f, listOf(selfId, partnerId), birdEntityIds = listOf(5u))))
    }

    /** Seen from the nearest phone, by the phones it is toward or away from; none when it is beside them or could be anywhere around. */
    @Test
    fun aPositionIsSaidByThePhonesItIsTowardOrAwayFrom() {
        val phones = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 20.0, 0.0, displayName = "Sam's phone"), node(thirdId, false, 50.0, -60.0))
        fun whereAt(east: Double, north: Double, sigmaM: Double = 0.2): String? {
            val bird = entity(5u, east, north, relativeSigmaM = sigmaM, lastHeardSessionNs = 95 * SECOND_NS, positionCallId = 1u)
            val calls = listOf(call(1u, 95 * SECOND_NS, 0.9f, listOf(selfId, partnerId), birdEntityIds = listOf(5u)))
            return modelOf(picture(emptyList(), emptyList(), calls, nodes = phones, entities = listOf(bird))).headlineWhere?.text()
        }
        assertEquals("about 5.0\u00A0m from this phone, toward Sam's phone", whereAt(4.0, 3.0))
        assertEquals("about 5.0\u00A0m from this phone, away from Sam's phone", whereAt(-4.0, -3.0))
        assertEquals("about 5.0\u00A0m from this phone", whereAt(3.0, 4.0))
        assertEquals("about 1.0\u00A0m from this phone", whereAt(0.8, 0.6, sigmaM = 2.0))
        assertEquals("about 5.0\u00A0m from this phone", whereAt(4.0, 3.0, sigmaM = 1.0), "2 m to the side it would be beside the phones")
        assertEquals("about 5.0\u00A0m from Sam's phone, away from this phone", whereAt(24.0, 3.0))
    }

    @Test
    fun onlyAPositionOfThisVeryCallIsItsPosition() {
        val heardBy = listOf(selfId)
        val fed = listOf(5uL)
        assertEquals("heard by this phone", whereOf(call(2u, 95 * SECOND_NS, 0.9f, heardBy, birdEntityIds = fed)), "another call's position, however close in time")
        assertEquals("heard by this phone", modelOf(listOf(call(1u, 95 * SECOND_NS, 0.9f, heardBy, birdEntityIds = fed)), robin.copy(positionCallId = null)).headlineWhere?.text(), "not known whose position it is")
        assertEquals("heard by this phone", whereOf(call(1u, 95 * SECOND_NS, 0.9f, heardBy, birdEntityIds = listOf(5u, 6u))), "two birds: not known which")
    }

    /** Located at 40 s; heard again at 98 s by one phone. The host logs the old position with the new "last heard". */
    @Test
    fun aBirdHeardAgainIsNotPlacedWhereItWas() {
        val firstCall = call(1u, 40 * SECOND_NS, 0.9f, listOf(selfId, partnerId, thirdId), birdEntityIds = listOf(5u))
        val secondCall = call(2u, 98 * SECOND_NS, 0.9f, listOf(thirdId), birdEntityIds = listOf(5u))
        val model = modelOf(listOf(firstCall, secondCall), robin.copy(lastHeardSessionTimeNs = 98 * SECOND_NS, positionSessionTimeNs = 40 * SECOND_NS))
        assertEquals("2\u00A0s ago", model.headlineCall?.timeText())
        assertEquals("heard by Pixel 3a", model.headlineWhere?.text())
        assertEquals("last placed 1\u00A0min ago, about 4.5\u00A0m from Pixel 3a, toward this phone", model.headlineLastPlaced?.text())
        val row = model.birdCards.single()
        assertEquals("2\u00A0s ago", row.lastHeardText())
        assertEquals(listOf("heard by Pixel 3a · 2\u00A0s ago", "last placed 1\u00A0min ago, about 4.5\u00A0m from Pixel 3a, toward this phone"), row.locations.map { it.text() })
        assertEquals("Last call 2\u00A0s ago: heard only", model.statusDetails.single { it.kind == LiveStatusDetailKind.LAST_CALL }.text)
        assertTrue(LiveUserFacingText.HEARD_AGAIN_WITHOUT_POSITION_HINT in model.sceneHints, "the map still shows the old place")
    }

    /** An unnamed call can place a named bird, so the position can be newer than the newest named call. */
    @Test
    fun aLaterCallsPositionIsNotTheHeadlines() {
        val named = call(1u, 90 * SECOND_NS, 0.9f, listOf(selfId), birdEntityIds = listOf(5u))
        val unnamed = call(2u, 97 * SECOND_NS, 0.9f, listOf(selfId, partnerId, thirdId), label = null, birdEntityIds = listOf(5u))
        val model = modelOf(listOf(named, unnamed), robin.copy(positionCallId = 2u, lastHeardSessionTimeNs = 97 * SECOND_NS, positionSessionTimeNs = 97 * SECOND_NS))
        assertEquals(1uL, model.headlineCall?.callId)
        assertEquals("heard by this phone", model.headlineWhere?.text())
        assertNull(model.headlineLastPlaced, "placed after this call, not before it")
        assertEquals(listOf("heard by this phone · 10\u00A0s ago", "about 4.5\u00A0m from Pixel 3a, toward this phone · 3\u00A0s ago"), model.birdCards.first { it.commonName == "American Robin" }.locations.map { it.text() })
    }

    @Test
    fun aPositionOfAnUnknownCallSaysItsTimeIsUnknown() {
        val model = modelOf(listOf(call(2u, 98 * SECOND_NS, 0.9f, listOf(thirdId), birdEntityIds = listOf(5u))), robin.copy(positionCallId = null, positionSessionTimeNs = null))
        assertNull(model.headlineLastPlaced)
        assertEquals("last placed, time unknown, about 4.5\u00A0m from Pixel 3a, toward this phone", model.birdCards.single().locations.last().text())
    }

    @Test
    fun anUnidentifiedBirdHeardAgainIsNotPlacedWhereItWasEither() {
        val calls = listOf(
            call(1u, 40 * SECOND_NS, 0.9f, listOf(selfId, partnerId, thirdId), label = null, birdEntityIds = listOf(5u)),
            call(2u, 98 * SECOND_NS, 0.9f, listOf(thirdId), label = null, birdEntityIds = listOf(5u)),
        )
        val unidentified = entity(5u, 3.0, 4.0, label = null, relativeSigmaM = 1.0, lastHeardSessionNs = 98 * SECOND_NS, positionCallId = 1u, positionSessionNs = 40 * SECOND_NS)
        val row = modelOf(calls, unidentified).birdCards.single()
        assertEquals("2\u00A0s ago", row.lastHeardText())
        assertEquals(listOf("heard by Pixel 3a · 2\u00A0s ago", "last placed 1\u00A0min ago, about 4.5\u00A0m from Pixel 3a, toward this phone"), row.locations.map { it.text() })
    }

    @Test
    fun aPairBearingSaysEitherSideUnlessItPointsAlongTheLine() {
        fun whereAt(degrees: Double, nearer: UInt?) = modelOf(
            picture(
                listOf(bearing(degrees * PI / 180, nearer, 95 * SECOND_NS)), emptyList(),
                listOf(call(1u, 95 * SECOND_NS, 0.9f, listOf(selfId, partnerId), bearingCallId = 1u)),
            ),
        ).headlineWhere?.text()
        assertEquals("nearer SM-A037F than this one, either side of the line", whereAt(40.0, partnerId))
        assertEquals("roughly as near to SM-A037F as to this one, either side of the line", whereAt(90.0, null))
        assertEquals("at or beyond SM-A037F, straight along the line from this one", whereAt(4.0, partnerId))
    }

    @Test
    fun withoutAHeadlineThereIsNoLocation() {
        assertNull(modelOf(picture(emptyList(), emptyList())).headlineWhere)
    }

    @Test
    fun aStoppedOrStartingRunIsNotCalledListening() {
        val quiet = picture(emptyList(), emptyList())
        assertEquals("Not listening", modelOf(quiet, failure = "microphone lost").statusBar.stateText)
        assertEquals("Not listening", modelOf(quiet, FieldCaptureServiceState.FAILED).statusBar.stateText)
        val starting = FieldServiceStatus(FieldCaptureServiceState.STARTING, FieldServiceMode.CAPTURE)
        assertEquals(LiveStatusBarModel("Starting…", "Solo"), liveStatusBarModel(starting))
        assertEquals(LiveStatusBarModel("Listening", "Solo"), liveStatusBarModel(starting.copy(serviceState = FieldCaptureServiceState.RUNNING)))
        assertEquals(LiveStatusBarModel("Starting…", null), liveStatusBarModel(FieldServiceStatus()), "nothing to count yet")
    }
}

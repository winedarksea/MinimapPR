package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureCall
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

/** Where the headline says its call was: only what this call's own evidence supports. */
class LiveHeadlineLocationTest {
    private val triangle = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0), node(thirdId, false, 5.0, 8.0, displayName = "Pixel 3a"))
    private val robin = entity(5u, 3.0, 4.0, relativeSigmaM = 1.0, lastHeardSessionNs = 95 * SECOND_NS)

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

    private fun whereOf(call: FieldPictureCall): String? =
        modelOf(picture(emptyList(), emptyList(), listOf(call), nodes = triangle, entities = listOf(robin))).headlineWhere?.text()

    @Test
    fun aLocatedCallSaysHowFarFromTheNearestPhone() {
        assertEquals("about 4.5 m from Pixel 3a (±1.0 m)", whereOf(call(1u, 95 * SECOND_NS, 0.9f, listOf(selfId, partnerId), birdEntityIds = listOf(5u))))
    }

    @Test
    fun anEarlierPositionOfTheBirdIsNotTheNewCalls() {
        val heardBy = listOf(selfId)
        val fed = listOf(5uL)
        assertEquals("heard near this phone", whereOf(call(1u, 99 * SECOND_NS, 0.9f, heardBy, birdEntityIds = fed)), "the position is older than the call")
        assertEquals("heard near this phone", whereOf(call(1u, 95 * SECOND_NS, 0.3f, heardBy, birdEntityIds = fed).copy(localizable = false)), "too weak to locate")
        assertEquals("heard near this phone", whereOf(call(1u, null, 0.9f, heardBy, birdEntityIds = fed)), "no capture time to compare")
        assertEquals("heard near this phone", whereOf(call(1u, 95 * SECOND_NS, 0.9f, heardBy, birdEntityIds = listOf(5u, 6u))), "two birds: not known which")
    }

    @Test
    fun aPairBearingSaysEitherSideUnlessItPointsAlongTheLine() {
        fun whereAt(degrees: Double, nearer: UInt?) = modelOf(
            picture(
                listOf(bearing(degrees * PI / 180, nearer, 95 * SECOND_NS)), emptyList(),
                listOf(call(1u, 95 * SECOND_NS, 0.9f, listOf(selfId, partnerId), bearingCallId = 1u)),
            ),
        ).headlineWhere?.text()
        assertEquals("40° off the line, SM-A037F's end (±3°), either side", whereAt(40.0, partnerId))
        assertEquals("broadside to the line (±3°), either side", whereAt(90.0, null))
        assertEquals("along the line, past SM-A037F (±3°)", whereAt(4.0, partnerId))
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

package com.minimappr.field.session

import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureDetection
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.live.LiveEntityPositionUncertaintyReader
import com.minimappr.field.ui.live.LiveTestPictures
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.detection
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import com.minimappr.field.ui.live.liveScreenModel
import com.minimappr.field.ui.live.text
import com.minimappr.field.ui.live.timeText
import com.minimappr.field.ui.notificationSpecies
import com.minimappr.field.ui.withAgeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/** A call keeps the time it once had after the picture stops carrying what it came from. */
class FieldCallCaptureTimeMemoryTest {
    private val memory = FieldCallCaptureTimeMemory()
    private val robin = call(1u, 95 * SECOND_NS, 0.6f, listOf(selfId))
    private val anchorlessWren = call(2u, null, 0.9f, listOf(partnerId), label = wrenId)

    private fun window(sequence: Int, seconds: Long, callId: ULong = 2u) =
        detection(partnerId, seconds * SECOND_NS, 0.9f, label = wrenId, callId = callId).copy(localSequence = sequence.toULong())

    private fun pictureOf(calls: List<FieldPictureCall>, windows: List<FieldPictureDetection> = emptyList()) = picture(emptyList(), windows, calls)

    /** What the session controller publishes for the next polled picture. */
    private fun poll(picture: FieldSessionPicture) = FieldServiceStatus(
        mode = FieldServiceMode.SESSION, speciesNames = LiveTestPictures.names, regional = FieldRegionalPicture.INACTIVE,
        session = FieldSessionStatus(isHost = true, picture = picture, callCaptureTimesNs = memory.remember(picture)),
    )

    private fun screen(status: FieldServiceStatus) = liveScreenModel(
        status, LiveTestPictures.liveViewConfiguration, LiveTestPictures.screenConfiguration, LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    )

    private fun lockScreen(status: FieldServiceStatus) = status.notificationSpecies(LiveTestPictures.liveViewConfiguration)

    @Test
    fun anOldCallDoesNotTakeOverTheHeadlineWhenItsWindowLeavesThePicture() {
        val calls = listOf(robin, anchorlessWren)
        for (status in listOf(poll(pictureOf(calls, listOf(window(1, 80)))), poll(pictureOf(calls)), poll(pictureOf(calls)))) {
            assertEquals(1uL, screen(status).headlineCall?.callId)
            assertEquals(1uL, lockScreen(status)?.callId)
        }
    }

    @Test
    fun theHeadlineKeepsItsAgeOnScreenAndLockScreenWhenItsWindowLeavesThePicture() {
        poll(pictureOf(listOf(anchorlessWren), listOf(window(1, 90))))
        val status = poll(pictureOf(listOf(anchorlessWren)).copy(sessionTimeNs = 210 * SECOND_NS))
        val model = screen(status)
        assertEquals("2\u00A0min ago", assertNotNull(model.headlineCall).timeText())
        assertEquals(120.0, model.birdCards.single().lastHeardAgeSeconds)
        assertTrue(model.birdCards.single().locations.single().text().endsWith("2\u00A0min ago"), "the card's own line keeps the time too")
        assertEquals("heard by SM-A037F · 2\u00A0min ago", lockScreen(status)?.withAgeText(210 * SECOND_NS)?.text)
    }

    @Test
    fun theFirstWindowsTimeStaysWhenOnlyLaterWindowsAreStillListed() {
        memory.remember(pictureOf(listOf(anchorlessWren.copy(detectionCount = 2u)), listOf(window(1, 80), window(2, 83))))
        assertEquals(mapOf(2uL to 80 * SECOND_NS), memory.remember(pictureOf(listOf(anchorlessWren.copy(detectionCount = 2u)), listOf(window(2, 83)))))
    }

    @Test
    fun aListedWindowsRefittedTimeAndAnEarlierLateWindowAreFollowed() {
        memory.remember(pictureOf(listOf(anchorlessWren), listOf(window(1, 80))))
        assertEquals(81 * SECOND_NS, memory.remember(pictureOf(listOf(anchorlessWren), listOf(window(1, 81))))[2u])
        val twoWindows = anchorlessWren.copy(detectionCount = 2u)
        assertEquals(78 * SECOND_NS, memory.remember(pictureOf(listOf(twoWindows), listOf(window(2, 78))))[2u])
    }

    @Test
    fun anOnsetReplacesAWindowTimeAndSurvivesTheEndOfItsClockEpoch() {
        memory.remember(pictureOf(listOf(anchorlessWren), listOf(window(1, 80))))
        val anchored = anchorlessWren.copy(onsetSessionTimeNs = 82 * SECOND_NS, detectionCount = 2u)
        assertEquals(82 * SECOND_NS, memory.remember(pictureOf(listOf(anchored), listOf(window(1, 80))))[2u])
        assertEquals(82 * SECOND_NS, memory.remember(pictureOf(listOf(anchored.copy(onsetSessionTimeNs = null)), listOf(window(1, 80))))[2u])
    }

    @Test
    fun aCallThatLeftThePictureOrWhoseIdWasReusedIsForgotten() {
        val longCall = robin.copy(detectionCount = 5u)
        val untimed = robin.copy(onsetSessionTimeNs = null)
        memory.remember(pictureOf(listOf(longCall)))
        assertEquals(emptyMap(), memory.remember(pictureOf(listOf(untimed))), "one window where there were five: another call")
        memory.remember(pictureOf(listOf(longCall)))
        memory.remember(pictureOf(emptyList()))
        assertEquals(emptyMap(), memory.remember(pictureOf(listOf(untimed.copy(detectionCount = 5u)))))
        assertEquals(emptyMap(), FieldCallCaptureTimeMemory().remember(pictureOf(listOf(untimed))), "a new session knows nothing")
    }
}

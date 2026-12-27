package com.minimappr.field.heard

import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldCaptureServiceState.RUNNING
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldCallCaptureTimeMemory
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.ui.live.LiveTestPictures
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.dogId
import com.minimappr.field.ui.live.LiveTestPictures.humanId
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import com.minimappr.field.ui.live.headlineCall
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

private const val STARTED_AT_MS = 1_800_000_000_000L
/** How many calls a picture keeps. */
private const val PICTURE_CALL_CAPACITY = 50

/** As the service does once the run is up. */
internal fun HeardSessionCollector.asALiveRun() = apply { follow(RUNNING, FieldServiceMode.CAPTURE, SessionEntryState.Idle) }

class HeardSessionCollectorTest {
    private val captureTimes = FieldCallCaptureTimeMemory()

    private fun startingCollector(configuration: HeardSessionConfiguration = HeardSessionConfiguration()) =
        HeardSessionCollector(configuration, LiveTestPictures.liveViewConfiguration, STARTED_AT_MS)

    private fun collector(configuration: HeardSessionConfiguration = HeardSessionConfiguration()) = startingCollector(configuration).asALiveRun()

    /** The status after one poll at session second [seconds]. */
    private fun poll(
        seconds: Long,
        calls: List<FieldPictureCall>,
        bearings: List<FieldPictureCoupleBearing> = emptyList(),
        names: FieldSpeciesNameLookup = LiveTestPictures.names,
    ): FieldServiceStatus {
        val polled = picture(bearings, emptyList(), calls).copy(sessionTimeNs = seconds * SECOND_NS)
        val session = FieldSessionStatus(isHost = true, picture = polled, callCaptureTimesNs = captureTimes.remember(polled))
        return FieldServiceStatus(mode = FieldServiceMode.SESSION, speciesNames = names, session = session)
    }

    private fun wallClock(seconds: Long) = STARTED_AT_MS + seconds * 1_000

    private fun HeardSessionCollector.absorbAt(seconds: Long, status: FieldServiceStatus) = absorb(status, wallClock(seconds))
    private fun HeardSessionCollector.finishAt(seconds: Long, status: FieldServiceStatus) = assertNotNull(finish(status, wallClock(seconds)))

    private fun robin(id: Int, seconds: Long = id.toLong(), windows: UInt = 1u) = call(id.toULong(), seconds * SECOND_NS, 0.8f, listOf(selfId), windowCount = windows)

    /** One call a second; the picture holds the last 50. */
    private fun HeardSessionCollector.hear(callCount: Int): HeardSession {
        val all = (1..callCount).map(::robin)
        for (now in 1..callCount) absorbAt(now.toLong(), poll(now.toLong(), all.take(now).takeLast(PICTURE_CALL_CAPACITY)))
        return finishAt(callCount.toLong(), poll(callCount.toLong(), all.takeLast(PICTURE_CALL_CAPACITY)))
    }

    @Test
    fun callsThatLeftThePictureAreStillListed() {
        val heard = collector().hear(callCount = 120)
        assertEquals((120L downTo 1L).map(::wallClock), heard.calls.map { it.capturedAtUnixMs })
        assertEquals(0, heard.leftOutCallCount)
        assertEquals(STARTED_AT_MS to wallClock(120), heard.startedAtUnixMs to heard.endedAtUnixMs)
    }

    @Test
    fun aCallKeepsTheHeadlinesMark() {
        fun wren(id: Int, score: Float) = call(id.toULong(), id * SECOND_NS, score, listOf(selfId), label = wrenId)
        val status = poll(9, listOf(robin(1), wren(2, 0.69f), wren(3, 0.7f))).copy(regional = LiveTestPictures.regionWhereWrensAreRare)
        val heard = collector().finishAt(9, status)
        assertEquals(listOf(FieldRegionalMark.UNUSUAL, FieldRegionalMark.UNCERTAIN, FieldRegionalMark.NONE), heard.calls.map { it.regionalMark })
    }

    @Test
    fun onlyWhatTheHeadlineMayShowIsListed() {
        val calls = listOf(
            robin(1),
            call(2u, 2 * SECOND_NS, 0.9f, listOf(selfId), label = humanId),
            call(3u, 3 * SECOND_NS, 0.9f, listOf(selfId), label = dogId),
            call(4u, 4 * SECOND_NS, 0.9f, listOf(selfId), label = 9_999u),
            call(5u, 5 * SECOND_NS, 0.9f, listOf(selfId), label = null),
        )
        for (count in 1..calls.size) {
            val status = poll(10, calls.take(count))
            val heard = collector().finishAt(10, status)
            assertEquals(listOfNotNull(status.headlineCall(LiveTestPictures.liveViewConfiguration)?.commonName), heard.calls.map { it.commonName })
        }
    }

    @Test
    fun aCallThatTurnsOutToBeAVoiceIsTakenOffAgain() {
        val collector = collector()
        collector.absorbAt(5, poll(5, listOf(robin(1), robin(2))))
        val heard = collector.finishAt(6, poll(6, listOf(robin(1), call(2u, 2 * SECOND_NS, 0.95f, listOf(selfId), label = humanId, windowCount = 2u))))
        assertEquals(listOf<Long?>(wallClock(1)), heard.calls.map { it.capturedAtUnixMs })
    }

    @Test
    fun aCallIsNamedOnceItsNamesHaveLoaded() {
        val collector = collector()
        collector.absorbAt(2, poll(2, listOf(robin(1)), names = FieldSpeciesNameLookup.NONE))
        assertEquals(listOf("American Robin"), collector.finishAt(3, poll(3, listOf(robin(1)))).calls.map { it.commonName })
    }

    @Test
    fun aCallKeepsItsLatestNameAndTheDirectionThePictureDropped() {
        val collector = collector()
        val pairCall = call(1u, 10 * SECOND_NS, 0.5f, listOf(selfId, partnerId), bearingCallId = 1u)
        collector.absorbAt(12, poll(12, listOf(pairCall), listOf(bearing(40 * PI / 180, partnerId, 10 * SECOND_NS))))
        val renamed = call(1u, 10 * SECOND_NS, 0.9f, listOf(selfId, partnerId), label = wrenId, windowCount = 2u)
        val only = collector.finishAt(90, poll(90, listOf(renamed))).calls.single()
        assertEquals("House Wren", only.commonName)
        assertTrue("SM-A037F's end" in only.whereText && "either side" in only.whereText, only.whereText)
        assertEquals(wallClock(10), only.capturedAtUnixMs)
    }

    @Test
    fun aCallWithoutADirectionSaysWhoHeardItAndNoTimeIsMadeUp() {
        val only = collector().finishAt(20, poll(20, listOf(call(1u, null, 0.9f, listOf(partnerId))))).calls.single()
        assertEquals("heard near SM-A037F", only.whereText)
        assertNull(only.capturedAtUnixMs)
    }

    @Test
    fun aLateReportTakesItsEarlierPlace() {
        val heard = collector().finishAt(30, poll(30, listOf(robin(1, seconds = 20), call(2u, 5 * SECOND_NS, 0.9f, listOf(partnerId), label = wrenId))))
        assertEquals(listOf("American Robin", "House Wren"), heard.calls.map { it.commonName })
    }

    @Test
    fun pastTheLimitTheOldestAreLeftOutAndCounted() {
        val heard = collector(HeardSessionConfiguration(maximumCallCount = 30)).hear(callCount = 80)
        assertEquals((80L downTo 51L).map(::wallClock), heard.calls.map { it.capturedAtUnixMs })
        assertEquals(50, heard.leftOutCallCount)
    }

    @Test
    fun anIdReusedByARewrittenLogIsAnotherCall() {
        val collector = collector()
        collector.absorbAt(12, poll(12, listOf(robin(1, seconds = 10, windows = 3u))))
        val heard = collector.finishAt(62, poll(62, listOf(robin(1, seconds = 60, windows = 1u))))
        assertEquals(listOf<Long?>(wallClock(60), wallClock(10)), heard.calls.map { it.capturedAtUnixMs })
    }

    @Test
    fun aCallThatLostWindowsToARewrittenLogIsNotListedTwice() {
        val collector = collector()
        collector.absorbAt(12, poll(12, listOf(robin(1, seconds = 10, windows = 3u))))
        assertEquals(1, collector.finishAt(13, poll(13, listOf(robin(1, seconds = 10, windows = 1u)))).calls.size)
    }

    private fun vagrant(id: Int, heardBy: List<UInt> = listOf(selfId, partnerId), windows: UInt = 2u, score: Float = 0.4f, startedAt: Long = id * SECOND_NS) =
        call(id.toULong(), startedAt, score, heardBy, label = wrenId, windowCount = windows)

    private fun HeardSession.capturedAtSeconds() = calls.map { heard -> heard.capturedAtUnixMs?.let { (it - STARTED_AT_MS) / 1_000 } }

    /** A label change folds the host's log again: calls trimmed since come back into the picture. */
    @Test
    fun callsThatComeBackIntoThePictureAreListedOnce() {
        val collector = collector()
        val likely = (1..5).map(::robin)
        val uncertain = (6..35).map(::vagrant)
        for (now in 5..35) collector.absorbAt(now.toLong(), poll(now.toLong(), likely + uncertain.filter { it.callId <= now.toULong() }.takeLast(10)))
        val heard = collector.finishAt(36, poll(36, likely + uncertain))
        assertEquals((35L downTo 1L).toList(), heard.capturedAtSeconds())
    }

    /** The labels arrive late: likely calls the picture had already dropped come back, some never seen before. */
    @Test
    fun aCallSeenForTheFirstTimeAfterItsSuccessorsTakesItsLoggedPlace() {
        val collector = collector()
        val untimed = call(2u, null, 0.8f, listOf(selfId))
        collector.absorbAt(5, poll(5, listOf(robin(1), robin(3), robin(4))))
        val heard = collector.finishAt(6, poll(6, listOf(robin(1), untimed, robin(3), robin(4))))
        assertEquals(listOf(4L, 3L, null, 1L), heard.capturedAtSeconds())
    }

    /** The second phone's late report makes a trimmed call anew, from that one report alone. */
    @Test
    fun aPoorerRecordOfAReturningCallKeepsTheFullerOneAndItsPlace() {
        val collector = collector()
        val pairCall = call(1u, 10 * SECOND_NS, 0.6f, listOf(selfId), label = wrenId, windowCount = 2u, bearingCallId = 1u)
        collector.absorbAt(12, poll(12, listOf(pairCall), listOf(bearing(40 * PI / 180, partnerId, 10 * SECOND_NS))))
        collector.absorbAt(20, poll(20, (2..11).map { vagrant(it, startedAt = (10L + it) * SECOND_NS) }))
        val late = call(1u, 12 * SECOND_NS, 0.3f, listOf(partnerId), windowCount = 1u)
        val heard = collector.finishAt(30, poll(30, (3..11).map { vagrant(it, startedAt = (10L + it) * SECOND_NS) } + late))
        assertEquals((21L downTo 12L).toList() + 10L, heard.capturedAtSeconds())
        assertEquals("House Wren", heard.calls.last().commonName)
        assertTrue("SM-A037F's end" in heard.calls.last().whereText, heard.calls.last().whereText)
    }

    @Test
    fun aPoorerRecordAddsThePhoneItNames() {
        val collector = collector()
        collector.absorbAt(12, poll(12, listOf(robin(1, seconds = 10))))
        collector.absorbAt(13, poll(13, emptyList()))
        val only = collector.finishAt(14, poll(14, listOf(call(1u, 10 * SECOND_NS, 0.3f, listOf(partnerId))))).calls.single()
        val both = collector().finishAt(12, poll(12, listOf(call(1u, 10 * SECOND_NS, 0.8f, listOf(selfId, partnerId))))).calls.single()
        assertEquals(both.whereText, only.whereText)
    }

    /** Nor may a voice come back as a bird from one late report. */
    @Test
    fun aVoiceThatReturnsWithFewerWindowsStaysOff() {
        val collector = collector()
        collector.absorbAt(5, poll(5, listOf(call(1u, SECOND_NS, 0.95f, listOf(selfId), label = humanId, windowCount = 2u))))
        collector.absorbAt(6, poll(6, emptyList()))
        assertEquals(emptyList(), collector.finishAt(7, poll(7, listOf(robin(1)))).calls)
    }

    /** The other phone's late report alone, of a sound that is not listed, is no better window. */
    @Test
    fun aThinnerRecordOfAnUnlistedSoundRemovesNoBird() {
        for (otherLabel in listOf(dogId, humanId, 9_999u, null)) {
            val collector = collector()
            collector.absorbAt(5, poll(5, listOf(call(1u, SECOND_NS, 0.8f, listOf(selfId, partnerId), windowCount = 2u))))
            collector.absorbAt(6, poll(6, emptyList()))
            val thinner = call(1u, SECOND_NS, 0.9f, listOf(partnerId), label = otherLabel, windowCount = 1u)
            assertEquals(listOf("American Robin"), collector.finishAt(7, poll(7, listOf(thinner))).calls.map { it.commonName }, "label $otherLabel")
        }
    }

    @Test
    fun uncertainCallsAreLeftOutBeforeCertainOnes() {
        val collector = collector(HeardSessionConfiguration(maximumCallCount = 3))
        val calls = listOf(robin(1), vagrant(2), robin(3), vagrant(4), vagrant(5), vagrant(6))
        fun status(now: Int) = poll(now.toLong(), calls.take(now)).copy(regional = LiveTestPictures.regionWhereWrensAreRare)
        for (now in 1..6) collector.absorbAt(now.toLong(), status(now))
        val heard = collector.finishAt(6, status(6))
        assertEquals(listOf(6L, 3L, 1L), heard.capturedAtSeconds())
        assertEquals(3, heard.leftOutCallCount)
    }

    @Test
    fun onlyCertainCallsStillLoseTheOldest() {
        val heard = collector(HeardSessionConfiguration(maximumCallCount = 2)).finishAt(4, poll(4, listOf(robin(1), robin(2), robin(3))).copy(regional = LiveTestPictures.regionWhereWrensAreRare))
        assertEquals(listOf(3L, 2L), heard.capturedAtSeconds())
    }

    @Test
    fun aCallLeftOutAtTheLimitStaysOutWhenItReturns() {
        val collector = collector(HeardSessionConfiguration(maximumCallCount = 3))
        for (now in 1..6) collector.absorbAt(now.toLong(), poll(now.toLong(), listOf(robin(now))))
        val heard = collector.finishAt(7, poll(7, (1..6).map(::robin)))
        assertEquals(listOf(6L, 5L, 4L), heard.capturedAtSeconds())
        assertEquals(3, heard.leftOutCallCount)
    }

    /** A full list of robins, then a wren that comes in uncertain and is [next] in the picture after. */
    private fun heardAfterAnUncertainCallWasLeftOut(next: FieldPictureCall): HeardSession {
        val collector = collector(HeardSessionConfiguration(maximumCallCount = 3))
        val robins = (1..3).map(::robin)
        fun status(now: Long, last: FieldPictureCall) = poll(now, robins + last).copy(regional = LiveTestPictures.regionWhereWrensAreRare)
        collector.absorbAt(4, status(4, vagrant(4)))
        collector.absorbAt(5, status(5, next))
        return collector.finishAt(6, status(6, next))
    }

    @Test
    fun aCallLeftOutWhileUncertainComesInOnceItIsCertain() {
        val heard = heardAfterAnUncertainCallWasLeftOut(vagrant(4, windows = 3u, score = 0.95f))
        assertEquals(listOf(4L, 3L, 2L), heard.capturedAtSeconds())
        assertEquals(1, heard.leftOutCallCount, "the oldest robin")
    }

    @Test
    fun aCallLeftOutWhileUncertainIsNoLeftOutBirdOnceItIsAVoice() {
        val heard = heardAfterAnUncertainCallWasLeftOut(call(4u, 4 * SECOND_NS, 0.95f, listOf(selfId, partnerId), label = humanId, windowCount = 3u))
        assertEquals(listOf(3L, 2L, 1L) to 0, heard.capturedAtSeconds() to heard.leftOutCallCount)
    }

    @Test
    fun anUncertainCallLeftOutStaysOutWhileUncertainOrFromAThinnerRecord() {
        for (next in listOf(vagrant(4, windows = 3u, score = 0.6f), robin(4))) {
            val heard = heardAfterAnUncertainCallWasLeftOut(next)
            assertEquals(listOf(3L, 2L, 1L) to 1, heard.capturedAtSeconds() to heard.leftOutCallCount)
        }
    }

    @Test
    fun aRunThatHeardNothingIsEmptyAndOneThatNeverListenedIsNone() {
        assertEquals(emptyList(), collector().finishAt(5, poll(5, emptyList())).calls)
        assertNull(collector().finish(FieldServiceStatus(mode = FieldServiceMode.SESSION, session = FieldSessionStatus()), wallClock(5)))
    }

    @Test
    fun aStartThatIsCancelledHasAListOnlyIfSomethingWasHeard() {
        val connecting = SessionEntryState.Preparing(SessionEntryPreparationStep.CONNECTING_TO_HOST, SessionTransportKind.LOCAL_WIFI)
        fun cancelledJoin() = startingCollector().apply {
            follow(FieldCaptureServiceState.STARTING, FieldServiceMode.SESSION, SessionEntryState.Idle)
            follow(RUNNING, FieldServiceMode.SESSION, connecting)
            // Stopping it makes the entry Idle before the service has stopped.
            follow(RUNNING, FieldServiceMode.SESSION, SessionEntryState.Idle)
        }
        assertNull(cancelledJoin().finish(poll(5, emptyList()), wallClock(5)))
        assertEquals(1, cancelledJoin().finishAt(5, poll(5, listOf(robin(1)))).calls.size)
        val joined = cancelledJoin().apply { follow(RUNNING, FieldServiceMode.SESSION, SessionEntryState.Joined(SessionTransportKind.LOCAL_WIFI, "Pixel 7a")) }
        assertEquals(emptyList(), joined.finishAt(5, poll(5, emptyList())).calls)
    }

    @Test
    fun nothingIsCollectedAfterTheEnd() {
        val collector = collector()
        collector.finishAt(5, poll(5, listOf(robin(1))))
        collector.absorbAt(6, poll(6, listOf(robin(1), robin(6))))
        assertEquals(1, collector.finishAt(7, poll(7, listOf(robin(1), robin(6)))).calls.size)
    }
}

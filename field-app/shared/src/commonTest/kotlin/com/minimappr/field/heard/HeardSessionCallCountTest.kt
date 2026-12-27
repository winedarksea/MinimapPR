package com.minimappr.field.heard

import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.ui.heard.HeardSessionUserFacingText
import com.minimappr.field.ui.live.LiveTestPictures
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.humanId
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.robinId
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull

private const val LIST_LIMIT = 3
private const val RANDOM_RUN_COUNT = 3_000
private const val STEPS_PER_RUN = 14
private const val CALLS_PER_RUN = 9
private const val CALLS_IN_A_PICTURE = 5

/** Listed and left-out calls together are exactly the calls the run named. */
class HeardSessionCallCountTest {
    private fun newCollector() = HeardSessionCollector(HeardSessionConfiguration(maximumCallCount = LIST_LIMIT), LiveTestPictures.liveViewConfiguration, 0L).asALiveRun()

    private fun status(calls: List<FieldPictureCall>): FieldServiceStatus {
        val shown = picture(emptyList(), emptyList(), calls)
        return FieldServiceStatus(
            mode = FieldServiceMode.SESSION, speciesNames = LiveTestPictures.names, regional = LiveTestPictures.regionWhereWrensAreRare,
            session = FieldSessionStatus(isHost = true, picture = shown, callCaptureTimesNs = shown.callCaptureTimesNs()),
        )
    }

    private fun record(id: Int, label: UInt?, score: Float, windowCount: Int, heardBy: List<UInt> = listOf(selfId, partnerId)) =
        call(id.toULong(), id * SECOND_NS, score, heardBy, label = label, windowCount = windowCount.toUInt())

    private fun robin(id: Int, windowCount: Int = 2) = record(id, robinId, 0.8f, windowCount)
    private fun voice(id: Int, windowCount: Int) = record(id, humanId, 0.9f, windowCount)

    private fun heardAfter(vararg pictures: List<FieldPictureCall>): HeardSession {
        val collector = newCollector()
        pictures.forEach { collector.absorb(status(it), 100_000L) }
        return assertNotNull(collector.finish(status(pictures.last()), 100_000L))
    }

    @Test
    fun aCertainCallLeftOutIsNoLongerCountedOnceItIsAVoice() {
        val four = (1..4).map(::robin)
        assertEquals(1, heardAfter(four).leftOutCallCount)
        val heard = heardAfter(four, listOf(voice(1, windowCount = 3)) + four.drop(1))
        assertEquals(3 to 0, heard.calls.size to heard.leftOutCallCount)
        assertEquals(1, heardAfter(four, listOf(voice(1, windowCount = 1)) + four.drop(1)).leftOutCallCount, "a thinner record says nothing new")
    }

    @Test
    fun aListBelowItsLimitIsNotCalledFull() {
        val four = (1..4).map(::robin)
        val heard = heardAfter(four, four.dropLast(1) + voice(4, windowCount = 3))
        assertEquals(2 to 1, heard.calls.size to heard.leftOutCallCount)
        val text = HeardSessionUserFacingText.callCount(heard)
        assertFalse("the most this list holds" in text, text)
        assertEquals("2 of 3 calls are listed. The list was full, so uncertain calls were left out first, then the oldest.", text)
    }

    /**
     * Calls gain windows and change their label, leave the picture and come
     * back, whole or as one late report. The fullest record decides.
     */
    @Test
    fun listedAndLeftOutCallsAreExactlyTheNamedOnes() {
        val wrong = (0 until RANDOM_RUN_COUNT).mapNotNull(::miscountOfRun)
        assertEquals(emptyList(), wrong.take(3), "${wrong.size} of $RANDOM_RUN_COUNT runs")
    }

    private fun miscountOfRun(seed: Int): String? {
        val random = Random(seed)
        val labels = listOf(robinId, robinId, wrenId, humanId, null)
        fun fuller(id: Int, windowCount: Int) = record(id, labels.random(random), if (random.nextBoolean()) 0.4f else 0.9f, windowCount)
        val fullest = sortedMapOf<Int, FieldPictureCall>()
        val seen = mutableSetOf<Int>()
        val collector = newCollector()
        val history = mutableListOf<String>()
        lateinit var last: FieldServiceStatus
        repeat(STEPS_PER_RUN) {
            if (fullest.size < CALLS_PER_RUN) (fullest.size + 1).let { fullest[it] = fuller(it, windowCount = 2) }
            for (id in fullest.keys.toList()) {
                if (random.nextInt(4) == 0) fullest[id] = fuller(id, windowCount = fullest.getValue(id).detectionCount.toInt() + 1)
            }
            val shown = fullest.keys.shuffled(random).take(CALLS_IN_A_PICTURE).sorted()
            // A late report alone can only follow the whole record it was split from.
            val calls = shown.map { id -> if (id in seen && random.nextInt(5) == 0) record(id, labels.random(random), 0.3f, 1, listOf(partnerId)) else fullest.getValue(id).also { seen += id } }
            history += calls.joinToString { "${it.callId}:${it.labelId}x${it.detectionCount}" }
            last = status(calls)
            collector.absorb(last, 100_000L)
        }
        // Everything once more as it finally is, as when the host's log is folded again.
        last = status(fullest.values.toList())
        val heard = assertNotNull(collector.finish(last, 100_000L))
        val named = fullest.values.count { it.labelId == robinId || it.labelId == wrenId }
        val counted = heard.calls.size + heard.leftOutCallCount
        return if (counted == named && heard.calls.size <= LIST_LIMIT) null else "run $seed: ${heard.calls.size} + ${heard.leftOutCallCount}, named $named: $history"
    }
}

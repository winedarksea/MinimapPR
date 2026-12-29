package com.minimappr.field.chirplab

import com.minimappr.field.playback.FrameTimeAnchor
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

private const val SAMPLE_RATE_HZ = 48_000
private const val NANOSECONDS_PER_MILLISECOND = 1_000_000L

class ChirpLabSharedScheduleTest {
    /** Frame 0 was presented at monotonic 2 s; the wall clock reads 1 000 000 ms there. */
    private val anchor = FrameTimeAnchor(framePosition = 0, nanoTime = 2_000 * NANOSECONDS_PER_MILLISECOND)
    private val wallMinusMonotonicNanoseconds = (1_000_000L - 2_000L) * NANOSECONDS_PER_MILLISECOND

    private fun planner(count: Int = 3, slotOffsetMilliseconds: Int = 1_500) = ChirpLabSharedTimePlanner(
        ChirpLabSharedSchedule(1_005_000, slotOffsetMilliseconds, count, 1_030_000),
        periodMilliseconds = 4_000,
        sampleRateHz = SAMPLE_RATE_HZ,
        wallMinusMonotonicNanoseconds = wallMinusMonotonicNanoseconds,
        playbackAnchor = { anchor },
    )

    @Test
    fun emissionsSitAtAnchorPlusSlotPlusPeriodsOnTheWallClock() {
        val first = planner().firstEmissionAtOrAfter(0)
        // 1 005 000 + 1 500 ms is 6.5 s after frame 0.
        assertEquals(PlannedChirpLabEmission(0, 6_500L * SAMPLE_RATE_HZ / 1_000), first)
        assertEquals(PlannedChirpLabEmission(1, 10_500L * SAMPLE_RATE_HZ / 1_000), planner().next(first!!))
    }

    @Test
    fun aMissedSlotIsSkippedAndNeverShifted() {
        val pastTheFirst = 7_000L * SAMPLE_RATE_HZ / 1_000
        assertEquals(1L, planner().firstEmissionAtOrAfter(pastTheFirst)?.emissionIndex)
    }

    @Test
    fun noEmissionBeyondTheCount() {
        val last = planner().firstEmissionAtOrAfter(14_000L * SAMPLE_RATE_HZ / 1_000)!!
        assertEquals(2L, last.emissionIndex)
        assertNull(planner().next(last))
        assertNull(planner().firstEmissionAtOrAfter(20_000L * SAMPLE_RATE_HZ / 1_000))
    }

    @Test
    fun aHalfGivenScheduleIsRejected() {
        assertFailsWith<IllegalArgumentException> { ChirpLabSharedSchedule.fromLaunchValues(1_005_000, null, 3, 1_030_000) }
        assertNull(ChirpLabSharedSchedule.fromLaunchValues(null, null, null, null))
    }
}

package com.minimappr.field.capture

import com.minimappr.field.playback.FrameTimeAnchor
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class SilentCaptureDropDetectorTest {
    private val detector = SilentCaptureDropDetector(
        sampleRateHz = SAMPLE_RATE_HZ,
        stepThresholdNanoseconds = 15_000_000,
        minimumAnchorSpacingNanoseconds = 500_000_000,
    )

    private fun observeGap(framePosition: Long, nanoTime: Long): CaptureGapReport? = detector.observe(FrameTimeAnchor(framePosition, nanoTime)).gap

    @Test
    fun aRealSilentDropIsReportedOnceOnConfirmationWithItsSize() {
        // Pixel 10 Pro XL, 2026-11-26: 1.0 s of monotonic time, 22 848 frames; then a clean second.
        assertNull(observeGap(2_215_872, 134_989_044_754_055))
        assertNull(observeGap(2_238_720, 134_990_047_122_103), "held until the next timestamp confirms it")
        val report = assertNotNull(observeGap(2_286_720, 134_991_047_122_103))
        assertEquals(2_286_720, report.gotFrame)
        assertEquals(25_265, report.missingFrames)
        assertNull(observeGap(2_334_720, 134_992_047_122_103), "reported once, not again on the next clean step")
    }

    @Test
    fun aLateTimestampOutlierThatReturnsIsDiscardedNotReported() {
        assertNull(observeGap(0, 1_000_000_000))
        // 761 ms late (2026-12-05 AudioFlinger jitter), frames on time.
        assertNull(observeGap(48_000, 2_761_000_000))
        val observation = detector.observe(FrameTimeAnchor(96_000, 3_000_000_000))
        assertNull(observation.gap)
        assertTrue(observation.outlierDiscarded)
        assertNull(observeGap(144_000, 4_000_000_000))
    }

    @Test
    fun anEarlyTimestampOutlierIsDiscardedNotReported() {
        assertNull(observeGap(0, 1_000_000_000))
        // 40 ms early: the step in shows extra frames, the step out would look like a drop.
        assertNull(observeGap(48_000, 1_960_000_000))
        val observation = detector.observe(FrameTimeAnchor(96_000, 3_000_000_000))
        assertNull(observation.gap)
        assertTrue(observation.outlierDiscarded)
        assertNull(observeGap(144_000, 4_000_000_000))
    }

    @Test
    fun theBackToBackStartPairIsIgnored() {
        // Duplex start: awaitFirstValid then the sampler's immediate first poll, 3 ms apart with 20 ms of jitter.
        assertNull(observeGap(0, 1_000_000_000))
        val startPair = detector.observe(FrameTimeAnchor(0, 1_003_000_000))
        assertNull(startPair.gap)
        assertFalse(startPair.outlierDiscarded)
        assertNull(observeGap(48_000, 2_000_000_000))
        assertNull(observeGap(96_000, 3_000_000_000))
    }

    @Test
    fun exactlyTheThresholdIsNotADropAndOneFrameMoreIs() {
        val thresholdFrames = 720L // 15 ms at 48 kHz
        assertNull(observeGap(0, 1_000_000_000))
        assertNull(observeGap(48_000 - thresholdFrames, 2_000_000_000), "at the threshold: accepted, not held")
        assertNull(observeGap(96_000 - thresholdFrames - thresholdFrames - 1, 3_000_000_000), "one frame over: held")
        val report = assertNotNull(observeGap(144_000 - thresholdFrames - thresholdFrames - 1, 4_000_000_000))
        assertEquals(thresholdFrames + 1, report.missingFrames)
    }

    @Test
    fun oneHalBurstOfTimestampWanderIsNotADrop() {
        assertNull(observeGap(0, 1_000_000_000))
        assertNull(observeGap(48_000, 2_005_333_333))
        assertNull(observeGap(96_000, 3_000_000_000))
    }

    @Test
    fun aCaptureRestartIsNotADrop() {
        assertNull(observeGap(480_000, 10_000_000_000))
        assertNull(observeGap(960, 11_000_000_000))
        assertNull(observeGap(48_960, 12_000_000_000))
    }

    private companion object {
        const val SAMPLE_RATE_HZ = 48_000
    }
}

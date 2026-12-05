package com.minimappr.field.capture

import com.minimappr.field.playback.FrameTimeAnchor
import kotlin.math.abs

/**
 * What one capture timestamp revealed. [gap] is a confirmed silent drop;
 * [outlierDiscarded] means the previous timestamp looked like a gap (or an
 * early jump) but the next one showed no persistent offset, so it was
 * dropped as a single-timestamp outlier.
 */
data class SilentCaptureDropObservation(val gap: CaptureGapReport?, val outlierDiscarded: Boolean) {
    companion object {
        val NOTHING = SilentCaptureDropObservation(gap = null, outlierDiscarded = false)
    }
}

/**
 * Finds capture audio lost without a failed read. Android can deliver fewer
 * frames than real time with every read succeeding (Pixel 10 Pro XL,
 * 2026-11-26: 527 ms gone in one audio-server stall, `capture_gaps` 0).
 * `AudioRecord.getTimestamp` still shows it: between two timestamps the
 * monotonic clock advances further than the frame count explains.
 *
 * Confirm-before-report: a single timestamp can be off by far more than the
 * threshold without any loss (2026-12-05: one 761 ms outlier, 3 false
 * CLOCK_INVALIDATED in a run with 0 lost frames). Real loss leaves a
 * persistent offset, so an over-threshold step k-1→k (late *or* early) is
 * held and re-measured k-1→k+1 skipping k. Still over: report once, sized
 * from that span. Back within: k was an outlier. Cost: a real drop surfaces
 * one timestamp interval later.
 *
 * The threshold sits above one HAL burst of timestamp jitter (the Pixel 10's
 * timestamps wander by 256 frames = 5.33 ms); smaller drops are left to the
 * chirp-derived θ silent-gap check in minimappr-core.
 */
class SilentCaptureDropDetector(
    private val sampleRateHz: Int,
    private val stepThresholdNanoseconds: Long,
    /** Anchors closer than this to the reference are ignored (the duplex start's back-to-back first pair). */
    private val minimumAnchorSpacingNanoseconds: Long,
) {
    private var reference: FrameTimeAnchor? = null
    private var pending: FrameTimeAnchor? = null

    fun observe(anchor: FrameTimeAnchor): SilentCaptureDropObservation {
        val last = reference
        if (last == null || anchor.framePosition < last.framePosition) {
            // First anchor or a capture restart: nothing to measure against.
            reference = anchor
            pending = null
            return SilentCaptureDropObservation.NOTHING
        }
        if (anchor.nanoTime - last.nanoTime < minimumAnchorSpacingNanoseconds) return SilentCaptureDropObservation.NOTHING
        val span = measure(last, anchor)
        val held = pending
        if (held == null) {
            if (abs(span.missingNanoseconds) > stepThresholdNanoseconds) {
                pending = anchor
            } else {
                reference = anchor
            }
            return SilentCaptureDropObservation.NOTHING
        }
        // held (k) was suspicious; span is k-1 → k+1 with k skipped.
        reference = anchor
        pending = null
        if (span.missingNanoseconds > stepThresholdNanoseconds) {
            return SilentCaptureDropObservation(
                gap = CaptureGapReport(last.framePosition + span.expectedFrames, anchor.framePosition, span.missingFrames),
                outlierDiscarded = false,
            )
        }
        return SilentCaptureDropObservation(gap = null, outlierDiscarded = abs(span.missingNanoseconds) <= stepThresholdNanoseconds)
    }

    private class Span(val expectedFrames: Long, val missingFrames: Long, val missingNanoseconds: Long)

    private fun measure(from: FrameTimeAnchor, to: FrameTimeAnchor): Span {
        val expectedFrames = (to.nanoTime - from.nanoTime) * sampleRateHz / NANOSECONDS_PER_SECOND
        val missingFrames = expectedFrames - (to.framePosition - from.framePosition)
        return Span(expectedFrames, missingFrames, missingFrames * NANOSECONDS_PER_SECOND / sampleRateHz)
    }

    private companion object {
        const val NANOSECONDS_PER_SECOND = 1_000_000_000L
    }
}

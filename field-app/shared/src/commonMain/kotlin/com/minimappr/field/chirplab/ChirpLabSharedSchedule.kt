package com.minimappr.field.chirplab

import com.minimappr.field.playback.FrameTimeAnchor
import com.minimappr.field.playback.FrameTimeline
import kotlin.math.roundToLong

private const val NANOSECONDS_PER_MILLISECOND = 1_000_000L

/**
 * A sweep slot on a clock several phones share (the laptop's, given to each phone in its own wall clock):
 * emission k plays at `anchor + slot offset + k·period`. A phone plays [emissionCount] sweeps and ends its
 * own run at [stopAtWallMilliseconds] if nothing stops it first.
 */
data class ChirpLabSharedSchedule(
    val anchorWallMilliseconds: Long,
    val slotOffsetMilliseconds: Int,
    val emissionCount: Int,
    val stopAtWallMilliseconds: Long,
) {
    companion object {
        /** Null for a run without one; a partly given schedule is a caller's mistake, not a default. */
        fun fromLaunchValues(anchorWallMs: Long?, slotOffsetMs: Int?, emissionCount: Int?, stopAtWallMs: Long?): ChirpLabSharedSchedule? {
            if (anchorWallMs == null && slotOffsetMs == null && emissionCount == null && stopAtWallMs == null) return null
            return ChirpLabSharedSchedule(
                requireNotNull(anchorWallMs) { "anchor_wall_ms missing" },
                requireNotNull(slotOffsetMs) { "slot_offset_ms missing" },
                requireNotNull(emissionCount) { "emission_count missing" },
                requireNotNull(stopAtWallMs) { "stop_at_wall_ms missing" },
            )
        }
    }
}

/** Where a run's emissions sit on its own output-frame timeline; null when there are no more. */
interface ChirpLabEmissionSource {
    fun firstEmissionAtOrAfter(earliestFrame: Long): PlannedChirpLabEmission?

    fun next(after: PlannedChirpLabEmission): PlannedChirpLabEmission?
}

/**
 * [ChirpLabSharedSchedule] mapped onto output frames through the latest playback timestamp, so output
 * latency and drift of the audio clock are both absorbed at every emission. The wall-to-monotonic offset is
 * read once, so a wall clock step mid-run cannot move a slot.
 */
class ChirpLabSharedTimePlanner(
    private val schedule: ChirpLabSharedSchedule,
    periodMilliseconds: Int,
    sampleRateHz: Int,
    private val wallMinusMonotonicNanoseconds: Long,
    private val playbackAnchor: () -> FrameTimeAnchor,
) : ChirpLabEmissionSource {
    private val timeline = FrameTimeline(sampleRateHz)
    private val periodNanoseconds = periodMilliseconds * NANOSECONDS_PER_MILLISECOND
    private val firstSlotWallNanoseconds =
        (schedule.anchorWallMilliseconds + schedule.slotOffsetMilliseconds) * NANOSECONDS_PER_MILLISECOND

    init {
        require(periodMilliseconds > 0) { "period must be positive" }
        require(schedule.slotOffsetMilliseconds in 0 until periodMilliseconds) { "slot offset must lie inside one period" }
    }

    override fun firstEmissionAtOrAfter(earliestFrame: Long): PlannedChirpLabEmission? {
        val earliestWallNanoseconds = timeline.nanoTimeAtFrame(playbackAnchor(), earliestFrame) + wallMinusMonotonicNanoseconds
        val sinceFirst = earliestWallNanoseconds - firstSlotWallNanoseconds
        return emission(if (sinceFirst <= 0) 0 else (sinceFirst + periodNanoseconds - 1) / periodNanoseconds)
    }

    override fun next(after: PlannedChirpLabEmission): PlannedChirpLabEmission? = emission(after.emissionIndex + 1)

    private fun emission(index: Long): PlannedChirpLabEmission? {
        if (index >= schedule.emissionCount) return null
        val targetMonotonicNanoseconds = firstSlotWallNanoseconds + index * periodNanoseconds - wallMinusMonotonicNanoseconds
        return PlannedChirpLabEmission(index, timeline.frameAtNanoTime(playbackAnchor(), targetMonotonicNanoseconds).roundToLong())
    }
}

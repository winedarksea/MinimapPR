package com.minimappr.field.capture

import kotlin.concurrent.Volatile

/** Snapshot for the `SYNC_STATUS` dumpsys line. */
data class SilentCaptureDropCounterSnapshot(
    val silentGapsReported: Long,
    val timestampOutliersDiscarded: Long,
    /** Null until a silent gap has been reported. */
    val lastSilentGapMissingMilliseconds: Long?,
)

/**
 * [SilentCaptureDropDetector] outcomes. One writer (the timestamp sampler);
 * dumpsys reads, so a slightly torn snapshot is acceptable.
 */
class SilentCaptureDropCounters {
    @Volatile private var silentGapsReported = 0L
    @Volatile private var timestampOutliersDiscarded = 0L
    @Volatile private var lastSilentGapMissingMilliseconds: Long? = null

    fun recordSilentGap(missingMilliseconds: Long) {
        silentGapsReported += 1
        lastSilentGapMissingMilliseconds = missingMilliseconds
    }

    fun recordOutlierDiscarded() {
        timestampOutliersDiscarded += 1
    }

    fun snapshot() = SilentCaptureDropCounterSnapshot(silentGapsReported, timestampOutliersDiscarded, lastSilentGapMissingMilliseconds)
}

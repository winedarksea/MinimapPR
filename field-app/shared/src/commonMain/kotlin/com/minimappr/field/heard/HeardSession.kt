package com.minimappr.field.heard

import com.minimappr.field.classify.FieldRegionalMark

/** One named call of a finished run: words only, no audio and no way back to any. */
data class HeardCall(
    val commonName: String,
    /** Null when this phone never could place the call in time. */
    val capturedAtUnixMs: Long?,
    /** The call's own direction, else the phones that heard it. */
    val whereText: String,
    val regionalMark: FieldRegionalMark,
)

/** What a finished run named, newest first. */
data class HeardSession(
    val startedAtUnixMs: Long,
    val endedAtUnixMs: Long,
    val calls: List<HeardCall>,
    /** Older calls dropped at [HeardSessionConfiguration.maximumCallCount]; the list says so when not 0. */
    val leftOutCallCount: Int = 0,
    /** Also when only a left-out one was a drone or a gunshot. */
    val countsOtherSoundsThanBirds: Boolean = false,
)

data class HeardSessionConfiguration(
    /** Calls kept per run, certain ones before uncertain, then the latest: several hours of a busy dawn chorus, about 200 kB of text. */
    val maximumCallCount: Int = 2_000,
    /**
     * A call that comes back with less detail is the same one when its capture
     * time moved at most this much: one window's length, as a late report may
     * time it by its own window. Beyond it the id is another call's: a new
     * host numbers from its own term, but two phones that take over at the
     * same moment claim one term, and the loser's calls lose their ids to the
     * winner's.
     */
    val sameCallMaximumTimeShiftSeconds: Double = 3.0,
)

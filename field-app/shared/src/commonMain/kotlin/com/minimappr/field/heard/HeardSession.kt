package com.minimappr.field.heard

import com.minimappr.field.classify.FieldRegionalMark

/** One named bird call of a finished run: words only, no audio and no way back to any. */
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
)

data class HeardSessionConfiguration(
    /** Calls kept per run, the latest ones: several hours of a busy dawn chorus, about 200 kB of text. */
    val maximumCallCount: Int = 2_000,
    /**
     * After the host's log was rewritten, a call with fewer windows is still
     * the same one when its species is the same and its capture time moved at
     * most this much (a clock refit); otherwise its id was reused.
     */
    val rewrittenCallMaximumTimeShiftSeconds: Double = 0.5,
)

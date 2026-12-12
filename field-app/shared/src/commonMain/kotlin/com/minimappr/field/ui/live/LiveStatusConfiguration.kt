package com.minimappr.field.ui.live

/**
 * Thresholds for the Live status line and its detail rows (clock health,
 * geometry freshness, last call). Display only: nothing here feeds the mesh.
 */
data class LiveStatusConfiguration(
    /**
     * A layout older than this is reported stale and blocks "ready to
     * locate". Two missed 90 s heartbeat rounds (`heartbeat_round_interval_ms`):
     * one late round is normal, two means ranging has stopped.
     */
    val layoutStaleAfterSeconds: Double = 180.0,
    /**
     * Three or more phones are "in a line" when their largest distance from
     * their best-fit line is below the larger of [collinearMinimumOffLineMeters]
     * and [collinearMinimumOffLineFractionOfLength] × their spread along it.
     * Arrival-time differences then cannot tell which side of the line a
     * sound is on. The fraction scales with the array (3 m off a 100 m trail
     * is still a line); the metres floor is the layout's own ranging noise
     * (phone layout σ ≈ 0.16 m), below which "off the line" is not measured.
     */
    val collinearMinimumOffLineMeters: Double = 0.3,
    val collinearMinimumOffLineFractionOfLength: Double = 0.1,
    /**
     * Worst clock offset 1σ above this is reported as loose (still synced).
     * 0.5 ms ≈ 17 cm of path difference, about the phone fix σ budget.
     */
    val clockOffsetSigmaLooseAboveSeconds: Double = 0.5e-3,
    /** Below this a clock σ is written in microseconds, above it in milliseconds. */
    val clockSigmaMicrosecondDisplayBelowSeconds: Double = 1e-3,
)

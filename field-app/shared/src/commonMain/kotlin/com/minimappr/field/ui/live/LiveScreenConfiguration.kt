package com.minimappr.field.ui.live

/**
 * Live-screen knobs added with the scene model (the older plot / list knobs
 * stay in `FieldLiveViewConfiguration`, which the notification shares).
 * Display only: nothing here feeds the mesh.
 */
data class LiveScreenConfiguration(
    /**
     * A tracked bird is drawn as a position only when its relative 1σ
     * horizontal radius (`FieldPictureEntity.relativeHorizontalSigmaM`, island
     * frame, no GNSS anchor error) is at most this many metres. Same units as
     * the compared quantity: 1σ radius, metres. Above it, or with no relative
     * σ, the bird falls back to its direction or to "heard nearby". The
     * triangle bench drew confident dots 3-4 m out on the wrong side because
     * nothing gated them.
     */
    val positionMaximumRelativeHorizontalOneSigmaRadiusMeters: Double = 3.0,
    /** Located sounds (bird entities) drawn at once, newest first. */
    val sceneMaximumEntityCount: Int = 8,
    /** "Heard nearby" rings drawn at once (newest sounds that have no direction or position). */
    val sceneMaximumHeardNearbyCount: Int = 3,
    /** Positions (with their uncertainty) widen the fitted scene by this factor so their circles stay inside. */
    val sceneEntityExtentMarginFactor: Double = 1.1,
    /** Scene canvas inset as a fraction of its smaller side (keeps phones and the scale bar off the edge). */
    val sceneCanvasMarginFraction: Float = 0.08f,
    /** The fixed bar never takes more of the window than this; past it (large text in landscape) the bar scrolls. */
    val statusBarMaximumHeightFractionOfWindow: Float = 0.5f,
    /**
     * The headline takes its bird's position only when that position is at
     * most this much older than the call: the two times come from different
     * roundings, while a position from an earlier call is seconds older.
     */
    val headlinePositionMaximumLagSeconds: Double = 0.5,
    /** The cellular invite card's countdown re-renders this often. */
    val inviteCountdownRefreshMilliseconds: Long = 1_000,
)

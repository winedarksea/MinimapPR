package com.minimappr.field.ui.live

/**
 * Live-screen knobs added with the scene model (the older plot / list knobs
 * stay in `FieldLiveViewConfiguration`, which the notification shares).
 * Display only: nothing here feeds the mesh.
 */
data class LiveScreenConfiguration(
    /**
     * A located sound is drawn as a position only when its horizontal
     * uncertainty (1σ radius) is at most this. Above it, or when the picture
     * carries no uncertainty, the sound falls back to its direction or to
     * "heard nearby". The triangle bench drew confident dots 3-4 m out on the
     * wrong side because nothing gated them; a dot whose σ is as large as the
     * array-to-bird distance says nothing about "where".
     */
    val positionMaximumHorizontalUncertaintyMeters: Double = 3.0,
    /** Located sounds (bird entities) drawn at once, newest first. */
    val sceneMaximumEntityCount: Int = 8,
    /** "Heard nearby" rings drawn at once (newest sounds that have no direction or position). */
    val sceneMaximumHeardNearbyCount: Int = 3,
    /** Positions (with their uncertainty) widen the fitted scene by this factor so their circles stay inside. */
    val sceneEntityExtentMarginFactor: Double = 1.1,
    /** Scene canvas inset as a fraction of its smaller side (keeps phones and the scale bar off the edge). */
    val sceneCanvasMarginFraction: Float = 0.08f,
    /**
     * Font scale from which the header's Settings / Stop buttons sit under
     * the title instead of beside it (at 1.3x on a 360 dp phone the side
     * buttons leave the title under ~100 dp).
     */
    val headerStackedLayoutMinimumFontScale: Float = 1.3f,
    /** The cellular invite card's countdown re-renders this often. */
    val inviteCountdownRefreshMilliseconds: Long = 1_000,
)

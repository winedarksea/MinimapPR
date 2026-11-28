package com.minimappr.field.ui.live

/** A point in the scene frame, metres: x to the right, y up, as drawn. */
data class LiveScenePoint(val xM: Double, val yM: Double)

/** Which frame the scene's metres are in (the renderer draws every kind the same way). */
enum class LiveSceneFrameKind {
    /** No ranged partner: this phone alone at the origin. */
    SINGLE_PHONE,
    /**
     * Two ranged phones and no solved layout: this phone at the origin, the
     * partner at (d, 0). A pair cannot tell which side of its line a sound
     * is on, so its directions carry two mirrored rays.
     */
    SYNTHESIZED_PAIR,
    /**
     * The island's solved layout, moved so this phone is the origin and
     * turned so this phone → its lowest-id partner points along +x. The layout solve's own frame is arbitrary
     * (rotation, possibly a reflection), so the scene never claims north.
     */
    SOLVED_LAYOUT,
}

/** One species / sound across the list and the scene; a null label is an unnamed sound. */
data class LiveSoundKey(val labelId: UInt?)

data class LiveScenePhone(
    val nodeId: UInt,
    val displayName: String,
    val isSelf: Boolean,
    val position: LiveScenePoint,
    /** Layout 1σ horizontal uncertainty; null when the frame has none (synthesized pair, single phone). */
    val horizontalUncertaintyMeters: Double?,
)

/** A located sound that passed the uncertainty gate. */
data class LiveScenePosition(
    val soundKey: LiveSoundKey,
    val label: String,
    val position: LiveScenePoint,
    val horizontalUncertaintyMeters: Double,
    /** 0 = most recently heard. */
    val ageRank: Int,
)

/**
 * A direction shape: rays from [apex], all drawn alike, each with a ±σ
 * wedge unless [isUnclear]. A two-phone bearing has two rays mirrored about
 * the pair's line; a one-phone bearing fan has one. The renderer has no
 * pair-specific path: mirroring is just a second ray.
 */
data class LiveSceneDirection(
    val soundKey: LiveSoundKey,
    /** Species label beside the rays; only the newest direction carries one. */
    val label: String?,
    val apex: LiveScenePoint,
    /** The phone(s) whose arrivals gave this direction (one for a fan, the two of a pair). */
    val measuredByNodeIds: List<UInt>,
    /** Ray angles, radians counter-clockwise from +x. */
    val rayAnglesRad: List<Double>,
    val sigmaRad: Double?,
    /** σ too large (or unknown) to mean a sector: drawn as a thin dashed ray, no wedge. */
    val isUnclear: Boolean,
    /** 0 = newest; older ones fade. */
    val ageRank: Int,
    /** Near-field curves (hyperbola branches), one per ray, in scene metres; empty when far field. */
    val nearFieldCurves: List<List<LiveScenePoint>>,
)

/** A sound heard by a phone with no direction or position: a soft ring around that phone. */
data class LiveSceneHeardNearby(val soundKey: LiveSoundKey, val nodeId: UInt, val ageRank: Int)

/**
 * Everything the scene shows, in metres, independent of how it is drawn
 * (Canvas now; a map renderer can take the same model later).
 */
data class LiveSceneModel(
    val frameKind: LiveSceneFrameKind,
    val phones: List<LiveScenePhone>,
    val positions: List<LiveScenePosition>,
    val directions: List<LiveSceneDirection>,
    val heardNearby: List<LiveSceneHeardNearby>,
    /** Centre of the fitted view. */
    val viewCenter: LiveScenePoint,
    /** Half the side of the square view that must stay visible. */
    val viewHalfExtentMeters: Double,
    /** A 1/2/5 × 10^k length for the scale bar. */
    val scaleBarMeters: Double,
) {
    /** Phones synced into one frame with this phone (1 = alone). */
    val syncedPhoneCount: Int get() = phones.size
}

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

/**
 * One species / sound: groups the list and drives tap-to-highlight. A named
 * species is never a shape's identity (two robins are two shapes with the
 * same key); an unlabelled shape is its own sound, so two unidentified birds
 * are two cards and tapping one highlights only it.
 */
sealed interface LiveSoundKey {
    data class Species(val labelId: UInt) : LiveSoundKey

    /** [shapeId] null: the card of unlabelled calls the scene drew nothing for (highlights no shape). */
    data class Unidentified(val shapeId: LiveShapeId?) : LiveSoundKey

    companion object {
        fun of(labelId: UInt?, shapeId: LiveShapeId): LiveSoundKey = if (labelId == null) Unidentified(shapeId) else Species(labelId)
    }
}

val LiveSoundKey.labelId: UInt? get() = (this as? LiveSoundKey.Species)?.labelId

/**
 * What one drawn shape stands for: a tracked bird (host entity id), or a
 * single call no tracked bird is drawn for. Shapes are joined to the list by
 * this, never by species label, so a second robin cannot borrow the first
 * robin's position.
 */
sealed interface LiveShapeId {
    data class BirdEntity(val birdEntityId: ULong) : LiveShapeId

    data class Call(val callId: ULong) : LiveShapeId
}

/**
 * The call a tracked bird's place was determined for. The host keeps the
 * place when it hears the bird again and cannot locate it, so the place can
 * be older than the bird's last call.
 */
data class LivePlacement(
    /** Null: not known, as from a move no call made. */
    val callId: ULong?,
    /** Picture time minus that call; null when unknown. */
    val ageSeconds: Double?,
    /** The bird's newest call the picture still holds. */
    val birdsNewestCallId: ULong?,
) {
    /** The newest call did not give this place, or is not known to have. */
    val isOfAnotherCall: Boolean get() = birdsNewestCallId != null && birdsNewestCallId != callId
}

data class LiveScenePhone(
    val nodeId: UInt,
    val displayName: String,
    val isSelf: Boolean,
    val position: LiveScenePoint,
    /** Layout 1σ horizontal uncertainty; null when the frame has none (synthesized pair, single phone). */
    val horizontalUncertaintyMeters: Double?,
)

/** A tracked bird whose relative 1σ passed the position gate. */
data class LiveScenePosition(
    val shapeId: LiveShapeId.BirdEntity,
    val soundKey: LiveSoundKey,
    val label: String,
    val position: LiveScenePoint,
    /** Relative 1σ radius in the island frame (no GNSS anchor error): the gated quantity and the drawn circle. */
    val relativeHorizontalSigmaMeters: Double,
    /** Picture time minus this bird's last call; null without session times. */
    val lastHeardAgeSeconds: Double?,
    val placement: LivePlacement,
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
    /** A bird's one-phone fan, or one call's pair bearing. */
    val shapeId: LiveShapeId,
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
    /** Picture time minus the bird's last call (fan) or this call (pair); null without session times. */
    val lastHeardAgeSeconds: Double?,
    /** The call this direction was determined for: the pair's own, or the one that placed the bird. */
    val placement: LivePlacement,
    /** 0 = newest; older ones fade. */
    val ageRank: Int,
    /** Near-field curves (hyperbola branches), one per ray, in scene metres; empty when far field. */
    val nearFieldCurves: List<List<LiveScenePoint>>,
)

/**
 * A recent call with no direction or position drawn for it or its bird: a
 * soft ring around one phone that heard it (one entry per phone, same [shapeId]).
 */
data class LiveSceneHeardNearby(
    val shapeId: LiveShapeId.Call,
    val soundKey: LiveSoundKey,
    val nodeId: UInt,
    val lastHeardAgeSeconds: Double?,
    val ageRank: Int,
)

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
    /**
     * A solved layout whose handedness is not settled (island not
     * `mirrorResolved`): the whole scene may be the mirror image of the real
     * one. Surfaced as a scene hint rather than drawing both candidates,
     * which would double every shape.
     */
    val layoutMayBeMirrored: Boolean,
) {
    /** Phones synced into one frame with this phone (1 = alone). */
    val syncedPhoneCount: Int get() = phones.size
}

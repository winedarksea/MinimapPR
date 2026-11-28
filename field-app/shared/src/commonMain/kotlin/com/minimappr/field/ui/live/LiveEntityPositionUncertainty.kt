package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureEntity

/**
 * Key the entity's horizontal position uncertainty (major-axis radius of the
 * host's published likelihood contour, about 95 % in 2-D, metres)
 * travels under in the `SESSION_PICTURE` JSON (`entities[]`), mirroring the
 * field R2 appends to `FieldPictureEntity` ("horizontal position
 * uncertainty", defaulted, so older pictures simply lack it).
 */
const val ENTITY_HORIZONTAL_POSITION_UNCERTAINTY_JSON_KEY = "horizontal_position_uncertainty_m"

/**
 * Where the scene reads an entity's horizontal position uncertainty. Null
 * means unknown, and unknown is never drawn as a position: the gate fails
 * closed, which is the point of it (not a fallback).
 */
fun interface LiveEntityPositionUncertaintyReader {
    fun horizontalPositionUncertaintyMeters(entity: FieldPictureEntity): Double?

    companion object {
        val FROM_PICTURE = LiveEntityPositionUncertaintyReader { it.horizontalPositionUncertaintyM }
    }
}

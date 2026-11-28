package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureEntity

/**
 * Key the entity's horizontal position uncertainty (1σ radius, metres)
 * travels under in the `SESSION_PICTURE` JSON (`entities[]`), mirroring the
 * field R2 appends to `FieldPictureEntity` ("horizontal position
 * uncertainty", defaulted, so older pictures simply lack it).
 */
const val ENTITY_HORIZONTAL_POSITION_UNCERTAINTY_JSON_KEY = "horizontal_position_uncertainty_m"

/**
 * Where the scene reads an entity's horizontal position uncertainty. Null
 * means unknown, and unknown is never drawn as a position: the gate fails
 * closed, which is the point of it (not a fallback).
 *
 * Integration: once R2's appended `FieldPictureEntity` field is in the
 * generated bindings, [FROM_PICTURE] becomes
 * `LiveEntityPositionUncertaintyReader { it.horizontalPositionUncertaintyM }`
 * (one line, here). Until then the picture has no such field and every
 * entity reads as unknown.
 */
fun interface LiveEntityPositionUncertaintyReader {
    fun horizontalPositionUncertaintyMeters(entity: FieldPictureEntity): Double?

    companion object {
        val FROM_PICTURE = LiveEntityPositionUncertaintyReader { null }
    }
}

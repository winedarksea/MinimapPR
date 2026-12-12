package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureEntity

/**
 * Key the entity's published contour radius (2.465σ, GNSS anchor error
 * included; for drawing on a geographic map, never for the Live gate)
 * travels under in the `SESSION_PICTURE` JSON (`entities[]`).
 */
const val ENTITY_HORIZONTAL_POSITION_UNCERTAINTY_JSON_KEY = "horizontal_position_uncertainty_m"

/**
 * Where the scene reads the quantity the position gate compares: the
 * entity's relative 1σ horizontal radius in the island frame
 * (`relativeHorizontalSigmaM`, no anchor error). The contour radius is a
 * different quantity (2.465σ plus anchor error) and is deliberately not
 * read: gating on it hid good fixes behind GNSS error. Null means unknown,
 * and unknown is never drawn as a position (the gate fails closed).
 */
fun interface LiveEntityPositionUncertaintyReader {
    fun relativeHorizontalSigmaMeters(entity: FieldPictureEntity): Double?

    companion object {
        val FROM_PICTURE = LiveEntityPositionUncertaintyReader { it.relativeHorizontalSigmaM }
    }
}

package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldSessionPicture

/**
 * Hint under a scene whose layout handedness is unsettled. Kept here rather
 * than in `LiveUserFacingText` while that file is being reworked separately.
 */
const val LAYOUT_MAY_BE_MIRRORED_HINT =
    "The map may be flipped left-to-right: the phones have not yet settled which side is which."

/**
 * True unless the island's picture entry says its handedness is settled
 * (chirality locked by a chirp-bearing pair, or a confident GNSS anchor:
 * `mirrorResolved`). An island the picture does not describe is not known
 * to be settled, so it reads as possibly mirrored.
 */
internal fun FieldSessionPicture.layoutMayBeMirrored(layoutIslandId: UInt?): Boolean {
    val island = islands.firstOrNull { it.islandId == layoutIslandId } ?: return true
    return !(island.mirrorResolved || island.chiralityLocked)
}

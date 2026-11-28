package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldEmbeddingHeadLabels
import com.minimappr.field.classify.FieldSessionLabelNameLookup
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.sessionLabelId
import kotlin.test.Test
import kotlin.test.assertEquals

class LiveSoundCategoryTest {
    private val names = FieldSessionLabelNameLookup(
        birdnetNames = FieldSpeciesNameLookup.NONE,
        yamnetClassMap = null,
        droneHeadLabels = FieldEmbeddingHeadLabels(listOf("ambient", "drone", "coyote"), negativeLabel = "ambient"),
    )

    private fun droneHeadLabelId(row: Int): UInt = sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, row.toUInt())

    @Test
    fun droneHeadDroneIsItsOwnCategoryAndCoyoteStaysOther() {
        assertEquals(FieldSoundCategory.DRONE, names.soundCategory(droneHeadLabelId(1)))
        assertEquals(FieldSoundCategory.OTHER_SOUND, names.soundCategory(droneHeadLabelId(2)))
    }
}

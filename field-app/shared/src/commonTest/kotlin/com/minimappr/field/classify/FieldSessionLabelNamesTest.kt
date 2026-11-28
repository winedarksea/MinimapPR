package com.minimappr.field.classify

import com.minimappr.field.ffi.sessionLabelId
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class FieldSessionLabelNamesTest {
    private val robin = BirdnetV3Label("AMRO", "Turdus migratorius", "American Robin", "Aves")
    private val birdnetNames = FieldSpeciesNameLookup { labelId -> if (labelId == 11173) robin else null }
    private val classMap = YamnetClassMap.parse(
        sequenceOf("index,mid,display_name", "0,/m/09x0r,Speech", "1,/m/015p6,\"Bird vocalization, bird call, bird song\""),
    )
    private val droneLabels = FieldEmbeddingHeadLabels(listOf("ambient", "drone", "coyote"), "ambient")
    private val lookup = FieldSessionLabelNameLookup(birdnetNames, classMap, droneLabels)

    private fun labelId(modelId: UShort, row: Int) = sessionLabelId(modelId, row.toUInt()).toInt()

    @Test
    fun birdnetIdsAreUnchangedRows() {
        assertEquals(robin, lookup.labelFor(11173))
        assertEquals(11173, labelId(FieldClassifierModelIds.BIRDNET, 11173))
    }

    @Test
    fun yamnetAndDroneHeadRowsResolveInTheirOwnSpaces() {
        val bird = lookup.labelFor(labelId(FieldClassifierModelIds.YAMNET, 1))!!
        assertEquals("Bird vocalization, bird call, bird song", bird.commonName)
        assertEquals("/m/015p6", bird.scientificName)
        assertEquals(FieldSessionLabelNameLookup.YAMNET_TAXON_GROUP, bird.taxonGroup)
        val drone = lookup.labelFor(labelId(FieldClassifierModelIds.DRONE_HEAD, 1))!!
        assertEquals("Drone", drone.commonName)
        assertEquals(FieldSessionLabelNameLookup.DRONE_HEAD_TAXON_GROUP, drone.taxonGroup)
        assertEquals(FieldClassifierModelIds.DRONE_HEAD, sessionLabelClassifierModelId(labelId(FieldClassifierModelIds.DRONE_HEAD, 1).toUInt()))
    }

    @Test
    fun rowsOutsideTheLoadedFilesOrUnknownSpacesHaveNoName() {
        assertNull(lookup.labelFor(labelId(FieldClassifierModelIds.YAMNET, 2)))
        assertNull(lookup.labelFor(labelId(FieldClassifierModelIds.DRONE_HEAD, 3)))
        assertNull(FieldSessionLabelNameLookup(birdnetNames, null, null).labelFor(labelId(FieldClassifierModelIds.YAMNET, 0)))
        val unknownSpace = (UNUSED_LABEL_SPACE shl LABEL_SPACE_SHIFT)
        assertNull(lookup.labelFor(unknownSpace))
        assertNull(sessionLabelClassifierModelId(unknownSpace.toUInt()))
    }

    @Test
    fun classMapRejectsARowWhoseIndexDisagrees() {
        kotlin.test.assertFailsWith<IllegalArgumentException> {
            YamnetClassMap.parse(sequenceOf("index,mid,display_name", "1,/m/09x0r,Speech"))
        }
    }

    private companion object {
        const val UNUSED_LABEL_SPACE = 9
        const val LABEL_SPACE_SHIFT = 24
    }
}

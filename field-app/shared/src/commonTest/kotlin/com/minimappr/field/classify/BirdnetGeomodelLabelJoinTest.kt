package com.minimappr.field.classify

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class BirdnetGeomodelLabelJoinTest {
    private val audioLabels = BirdnetV3LabelTable.parse(
        sequenceOf(
            "ix,birdnet_id,scientific_name,common_name,taxon_group",
            "0,BN10,Turdus migratorius,American Robin,Aves",
            "1,BN99,Engine,Engine,Anthropogenic",
            "2,BN20,Strix aluco,Tawny Owl,Aves",
        ),
    )

    // Geomodel order differs from the audio order and carries a class the audio model lacks.
    private val geomodelLines = sequenceOf("BN20\tStrix aluco\tTawny Owl", "BN30\tOther sp\tOther", "BN10\tTurdus migratorius\tAmerican Robin")

    @Test
    fun occurrencesFollowAudioRowsByBirdnetIdWithNaNForMissingEntries() {
        val join = BirdnetGeomodelLabelJoin.build(geomodelLines, audioLabels)
        assertEquals(3, join.geomodelColumnCount)
        assertEquals(2, join.joinedAudioRowCount)
        val occurrences = join.occurrencesByAudioRow(floatArrayOf(0.01f, 0.5f, 0.99f))
        assertContentEquals(floatArrayOf(0.99f, Float.NaN, 0.01f), occurrences)
    }

    @Test
    fun aScoreVectorOfTheWrongLengthIsRefused() {
        val join = BirdnetGeomodelLabelJoin.build(geomodelLines, audioLabels)
        assertFailsWith<IllegalArgumentException> { join.occurrencesByAudioRow(FloatArray(2)) }
    }
}

package com.minimappr.field.classify

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class BirdnetV3LabelTableTest {
    // Same leading columns as the real V3 CSV, plus a quoted translated name.
    private val header = "ix,birdnet_id,scientific_name,common_name,taxon_group,inat_id,common_name_de"
    private val rows = listOf(
        "0,BN00001,Turdus migratorius,American Robin,Aves,12727,Wanderdrossel",
        "1,BN00002,Cyanocitta cristata,Blue Jay,Aves,8229,\"Blauhäher, \"\"Nord\"\"\"",
        "2,BN00003,Homo sapiens,\"Human, vocal\",Mammalia,43584,Mensch",
    )

    @Test
    fun parsesColumnsByHeaderNameAndHandlesQuotes() {
        val table = BirdnetV3LabelTable.parse((listOf(header) + rows).asSequence())
        assertEquals(3, table.size)
        assertEquals("American Robin", table[0].commonName)
        assertEquals("Cyanocitta cristata", table[1].scientificName)
        assertEquals("Human, vocal", table[2].commonName)
        assertEquals("Mammalia", table[2].taxonGroup)
    }

    @Test
    fun rowIndexMustMatchIxSoLabelIdIsTheModelColumn() {
        val shuffled = listOf(header, rows[1], rows[0])
        assertFailsWith<IllegalArgumentException> { BirdnetV3LabelTable.parse(shuffled.asSequence()) }
    }

    @Test
    fun missingColumnFailsLoudly() {
        assertFailsWith<IllegalArgumentException> {
            BirdnetV3LabelTable.parse(sequenceOf("ix,birdnet_id,scientific_name,taxon_group", "0,BN1,A b,Aves"))
        }
    }

    @Test
    fun scoredSpeciesRanksBestFirstAndCarriesTheRowIndex() {
        val table = BirdnetV3LabelTable.parse((listOf(header) + rows).asSequence())
        val ranked = table.scoredSpecies(floatArrayOf(0.1f, 0.7f, 0.3f), count = 2).admitted
        assertEquals(listOf(1, 2), ranked.map { it.labelId })
        assertEquals("Blue Jay", ranked.first().commonName)
        assertEquals(0.7f, ranked.first().score)
        assertFailsWith<IllegalArgumentException> { table.scoredSpecies(floatArrayOf(0.1f), count = 1) }
    }

    @Test
    fun rankHighestScoresMatchesAFullSort() {
        val scores = FloatArray(500) { ((it * 7919) % 503) / 503f }
        val expected = scores.indices.sortedByDescending { scores[it] }.take(5)
        assertEquals(expected, rankHighestScores(scores, 5))
    }
}

package com.minimappr.field.classify

import com.minimappr.field.FieldRegionalLikelihoodConfiguration
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.location.FieldStoredLocationFix
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

class FieldRegionalLikelihoodTest {
    private val labels = BirdnetV3LabelTable.parse(
        sequenceOf(
            "ix,birdnet_id,scientific_name,common_name,taxon_group",
            "0,BN1,Haemorhous mexicanus,House Finch,Aves",
            "1,BN2,Strix aluco,Tawny Owl,Aves",
            "2,BN3,Homo sapiens,Human,Mammalia",
            "3,BN4,Engine,Engine,Anthropogenic",
            "4,BN5,Acrocephalus rehsei,Nauru Reed Warbler,Aves",
            "5,BN6,Canis familiaris,Dog,Mammalia",
        ),
    )

    /** Occurrence per row; NaN = no geo entry. Records every call so tests can check recompute gating. */
    private class FakeGeomodel : FieldGeomodelOccurrenceSource {
        val calls = mutableListOf<Triple<Double, Double, Int>>()
        override fun occurrencesByAudioRow(latitudeDegrees: Double, longitudeDegrees: Double, week: Int): FloatArray {
            calls += Triple(latitudeDegrees, longitudeDegrees, week)
            return floatArrayOf(0.998f, 0.0001f, 0.0002f, 0.0001f, Float.NaN, 0.0f)
        }
    }

    private val geomodel = FakeGeomodel()
    private val configuration = FieldRegionalLikelihoodConfiguration()
    private val unusualReportScore = configuration.unusualSpeciesReportScore
    private val estimator = FieldRegionalLikelihoodEstimator(configuration, geomodel, labels, ::birdnetRowOfSessionLabelId)
    /** The region a host at Minneapolis publishes in week 48 (already rounded by the device). */
    private val minneapolis = FieldSessionRegion(45.0, -93.3, 48u)

    private fun birdnet(row: Int): UInt = sessionLabelId(FieldClassifierModelIds.BIRDNET, row.toUInt())

    @Test
    fun birdnetWeeksAreFourPerMonthOneBased() {
        assertEquals(1, birdnetWeekOfYear(1, 1))
        assertEquals(4, birdnetWeekOfYear(1, 22))
        assertEquals(4, birdnetWeekOfYear(1, 31))
        assertEquals(19, birdnetWeekOfYear(5, 15))
        assertEquals(45, birdnetWeekOfYear(12, 5))
        assertEquals(48, birdnetWeekOfYear(12, 22))
        assertEquals(48, birdnetWeekOfYear(12, 31))
    }

    @Test
    fun belowTheThresholdIsUnlikelyAndAboveIsLikely() {
        val picture = estimator.update(minneapolis, enabled = true)
        assertEquals(FieldRegionalCheckState.ACTIVE, picture.state)
        assertEquals(FieldRegionalLikelihood.LIKELY, picture.likelihoodFor(birdnet(0)))
        assertEquals(FieldRegionalLikelihood.UNLIKELY, picture.likelihoodFor(birdnet(1)))
        assertEquals(0.0001f, picture.occurrenceFor(birdnet(1)))
    }

    @Test
    fun exemptClassesAndLabelsWithoutAGeoEntryAreNeverFlagged() {
        val picture = estimator.update(minneapolis, enabled = true)
        for (row in listOf(2, 3, 4, 5)) {
            assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(birdnet(row)), "row $row")
            assertNull(picture.occurrenceFor(birdnet(row)), "row $row")
        }
    }

    @Test
    fun otherLabelSpacesAndMissingLabelsAreUnknown() {
        val picture = estimator.update(minneapolis, enabled = true)
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(sessionLabelId(FieldClassifierModelIds.YAMNET, 1u)))
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, 1u)))
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(null))
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(birdnet(labels.size + 10)))
    }

    @Test
    fun noRegionNoModelOrSettingOffFlagsNothing() {
        assertEquals(FieldRegionalCheckState.NO_LOCATION, estimator.update(null, enabled = true).state)
        assertEquals(FieldRegionalCheckState.DISABLED, estimator.update(minneapolis, enabled = false).state)
        val noModel = FieldRegionalLikelihoodEstimator(configuration, null, labels, ::birdnetRowOfSessionLabelId)
        assertEquals(FieldRegionalCheckState.NO_MODEL, noModel.update(minneapolis, enabled = true).state)
        for (picture in listOf(estimator.update(null, true), estimator.update(minneapolis, false), noModel.update(minneapolis, true))) {
            assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(birdnet(1)))
            assertTrue(picture.birdnetRowAdmission().admits(1, 0.3f), "an inactive check ranks nothing apart")
            assertEquals(FieldRegionalMark.NONE, picture.markFor(birdnet(1), 0.3f, markedUnlikelyByAPhone = false))
            assertTrue(picture.unlikelySpeciesLabelIds().isEmpty())
        }
        assertEquals(0, geomodel.calls.size, "an inactive check never runs the model")
    }

    @Test
    fun recomputesOnlyWhenTheSessionRegionChanges() {
        val first = estimator.update(minneapolis, enabled = true)
        assertSame(first, estimator.update(minneapolis.copy(), enabled = true), "same region: same picture, no model run")
        assertEquals(listOf(Triple(45.0, -93.3, 48)), geomodel.calls)
        estimator.update(minneapolis.copy(birdnetWeek = 1u), enabled = true)
        assertEquals(Triple(45.0, -93.3, 1), geomodel.calls.last())
        estimator.update(minneapolis.copy(latitudeDegrees = 45.1, birdnetWeek = 1u), enabled = true)
        assertEquals(3, geomodel.calls.size)
    }

    /**
     * Two phones, one with a fix of its own and one without, both evaluate
     * the region the host published: the same list, and the same verdicts.
     */
    @Test
    fun phonesReadingOneSessionRegionShareOneList() {
        val joinerWithoutFix = FieldRegionalLikelihoodEstimator(configuration, FakeGeomodel(), labels, ::birdnetRowOfSessionLabelId)
        val host = estimator.update(minneapolis, enabled = true)
        val joiner = joinerWithoutFix.update(minneapolis, enabled = true)
        assertEquals(FieldRegionalCheckState.ACTIVE, joiner.state)
        for (row in 0 until labels.size) {
            assertEquals(host.likelihoodFor(birdnet(row)), joiner.likelihoodFor(birdnet(row)), "row $row")
            assertEquals(host.birdnetRowAdmission().admits(row, 0.4f), joiner.birdnetRowAdmission().admits(row, 0.4f))
            for (score in listOf(0.25f, 0.69f, 0.7f, null)) assertEquals(host.markFor(birdnet(row), score, markedUnlikelyByAPhone = false), joiner.markFor(birdnet(row), score, markedUnlikelyByAPhone = false), "row $row at $score")
        }
    }

    @Test
    fun unlikelySpeciesRankWithTheOthersOnlyFromTheUnusualScoreAndExemptOnesAlways() {
        val admission = estimator.update(minneapolis, enabled = true).birdnetRowAdmission()
        assertTrue(admission.admits(0, 0.26f), "a likely species reports at any score")
        assertFalse(admission.admits(1, unusualReportScore - 0.01f), "an unlikely species below the unusual score is ranked apart")
        assertTrue(admission.admits(1, unusualReportScore), "a sure unlikely species still reports (flagged unusual)")
        for (row in listOf(2, 3, 4, 5)) assertTrue(admission.admits(row, 0.26f), "exempt or no geo entry: row $row")
    }

    @Test
    fun anUnlikelySpeciesIsUncertainBelowTheUnusualScoreAndUnusualFromIt() {
        val picture = estimator.update(minneapolis, enabled = true)
        assertEquals(FieldRegionalMark.UNCERTAIN, picture.markFor(birdnet(1), unusualReportScore - 0.01f, markedUnlikelyByAPhone = false))
        assertEquals(FieldRegionalMark.UNUSUAL, picture.markFor(birdnet(1), unusualReportScore, markedUnlikelyByAPhone = false))
        assertEquals(FieldRegionalMark.UNUSUAL, picture.markFor(birdnet(1), null, markedUnlikelyByAPhone = false), "no score is not a low score")
        assertEquals(FieldRegionalMark.NONE, picture.markFor(birdnet(0), 0.26f, markedUnlikelyByAPhone = false), "a likely species is never uncertain")
        for (row in listOf(2, 3, 4, 5)) assertEquals(FieldRegionalMark.NONE, picture.markFor(birdnet(row), 0.26f, markedUnlikelyByAPhone = false), "exempt or no geo entry: row $row")
        assertEquals(listOf(birdnet(1)), picture.unlikelySpeciesLabelIds())
    }

    /** The two kinds are cut to the top-N apart: an uncertain species takes no likely one's place. */
    @Test
    fun admissionAppliesBeforeTheRankedCut() {
        val admission = estimator.update(minneapolis, enabled = true).birdnetRowAdmission()
        val scores = floatArrayOf(0.5f, 0.6f, 0.4f, 0.1f, 0.1f, 0.1f)
        assertEquals(listOf(1, 0), labels.scoredSpecies(scores, count = 2).admitted.map { it.labelId })
        val ranking = labels.scoredSpecies(scores, count = 2, admission)
        assertEquals(listOf(0, 2), ranking.admitted.map { it.labelId })
        assertEquals(listOf(1), ranking.uncertain.map { it.labelId })
    }

    @Test
    fun aHostSharesItsFixOnlyWhileFlaggingIsOn() {
        val fix = FieldStoredLocationFix(44.987, -93.258, 1_500f, 0L, isApproximate = true)
        assertEquals(FieldSessionRegion(44.987, -93.258, 45u), hostSessionRegionFix(fix, 45, flaggingEnabled = true))
        assertNull(hostSessionRegionFix(fix, 45, flaggingEnabled = false))
        assertNull(hostSessionRegionFix(null, 45, flaggingEnabled = true))
    }
}

package com.minimappr.field.classify

import com.minimappr.field.FieldRegionalLikelihoodConfiguration
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.location.FieldStoredLocationFix
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertSame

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
    private val estimator = FieldRegionalLikelihoodEstimator(configuration, geomodel, labels, ::birdnetRowOfSessionLabelId)
    private val minneapolis = FieldStoredLocationFix(44.987, -93.258, 1_500f, 0L, isApproximate = true)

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
        val picture = estimator.update(minneapolis, week = 48, enabled = true)
        assertEquals(FieldRegionalCheckState.ACTIVE, picture.state)
        assertEquals(FieldRegionalLikelihood.LIKELY, picture.likelihoodFor(birdnet(0)))
        assertEquals(FieldRegionalLikelihood.UNLIKELY, picture.likelihoodFor(birdnet(1)))
        assertEquals(0.0001f, picture.occurrenceFor(birdnet(1)))
    }

    @Test
    fun exemptClassesAndLabelsWithoutAGeoEntryAreNeverFlagged() {
        val picture = estimator.update(minneapolis, week = 48, enabled = true)
        for (row in listOf(2, 3, 4, 5)) {
            assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(birdnet(row)), "row $row")
            assertNull(picture.occurrenceFor(birdnet(row)), "row $row")
        }
    }

    @Test
    fun otherLabelSpacesAndMissingLabelsAreUnknown() {
        val picture = estimator.update(minneapolis, week = 48, enabled = true)
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(sessionLabelId(FieldClassifierModelIds.YAMNET, 1u)))
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, 1u)))
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(null))
        assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(birdnet(labels.size + 10)))
    }

    @Test
    fun noFixNoModelOrSettingOffFlagsNothing() {
        assertEquals(FieldRegionalCheckState.NO_LOCATION, estimator.update(null, 48, enabled = true).state)
        assertEquals(FieldRegionalCheckState.DISABLED, estimator.update(minneapolis, 48, enabled = false).state)
        val noModel = FieldRegionalLikelihoodEstimator(configuration, null, labels, ::birdnetRowOfSessionLabelId)
        assertEquals(FieldRegionalCheckState.NO_MODEL, noModel.update(minneapolis, 48, enabled = true).state)
        for (picture in listOf(estimator.update(null, 48, true), estimator.update(minneapolis, 48, false), noModel.update(minneapolis, 48, true))) {
            assertEquals(FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(birdnet(1)))
        }
        assertEquals(0, geomodel.calls.size, "an inactive check never runs the model")
    }

    @Test
    fun recomputesOnlyOnAWeekChangeOrAMoveBeyondTheRecomputeDistance() {
        val first = estimator.update(minneapolis, week = 48, enabled = true)
        // ~1.1 km north: inside the 5 km gate, same picture object, no model run.
        assertSame(first, estimator.update(minneapolis.copy(latitudeDegrees = 44.997), week = 48, enabled = true))
        assertEquals(1, geomodel.calls.size)
        // Week rollover (48 → 1).
        estimator.update(minneapolis, week = 1, enabled = true)
        assertEquals(2, geomodel.calls.size)
        assertEquals(1, geomodel.calls.last().third)
        // ~11 km north: beyond the gate.
        estimator.update(minneapolis.copy(latitudeDegrees = 45.087), week = 1, enabled = true)
        assertEquals(3, geomodel.calls.size)
    }

    @Test
    fun greatCircleDistanceIsInMetres() {
        val oneDegreeNorth = minneapolis.copy(latitudeDegrees = minneapolis.latitudeDegrees + 1.0)
        assertEquals(111_195.0, greatCircleDistanceMeters(minneapolis, oneDegreeNorth), 50.0)
    }
}

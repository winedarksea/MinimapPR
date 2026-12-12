package com.minimappr.field.android.classify

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.minimappr.field.FieldRegionalLikelihoodConfiguration
import com.minimappr.field.classify.BirdnetGeomodelOnnxEvaluator
import com.minimappr.field.classify.BirdnetV3LabelTable
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldRegionalCheckState
import com.minimappr.field.classify.FieldRegionalLikelihood
import com.minimappr.field.classify.FieldRegionalLikelihoodEstimator
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.classify.loadBirdnetLabelTable
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.models.AndroidFieldModelStoreFactory
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The real bundled geomodel at the Phase 0 reference site
 * (docs/field_mode_progress/birdnet_v3.md "Geomodel V3.0.5"): local
 * winter birds LIKELY, the 2026-12-05 out-of-range detections UNLIKELY,
 * people and dogs never flagged. Needs the BirdNET labels pushed
 * (`push_birdnet_model.sh`); the geomodel itself is an APK asset.
 */
@RunWith(AndroidJUnit4::class)
class BirdnetGeomodelOnDeviceTest {
    private val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
    private val storeScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var labels: BirdnetV3LabelTable
    private lateinit var evaluator: BirdnetGeomodelOnnxEvaluator

    @Before
    fun loadModels() {
        val modelStore = AndroidFieldModelStoreFactory.createAndStart(targetContext, allowDownloadOverMeteredNetwork = { false }, scope = storeScope)
        labels = checkNotNull(loadBirdnetLabelTable(modelStore)) { "BirdNET labels missing: run field-app/scripts/push_birdnet_model.sh <serial>" }
        val loadStartMs = SystemClock.elapsedRealtime()
        evaluator = checkNotNull(BirdnetGeomodelOnnxEvaluator.loadOrNull(modelStore, labels)) { "bundled geomodel did not load" }
        Log.i(LOG_TAG, "geomodel load ${SystemClock.elapsedRealtime() - loadStartMs} ms")
    }

    @After
    fun release() {
        evaluator.close()
        storeScope.cancel()
    }

    private fun sessionIdOf(scientificName: String): UInt {
        val row = (0 until labels.size).first { labels[it].scientificName == scientificName }
        return sessionLabelId(FieldClassifierModelIds.BIRDNET, row.toUInt())
    }

    @Test
    fun referenceSiteVerdictsMatchPhaseZero() {
        val estimator = FieldRegionalLikelihoodEstimator(FieldRegionalLikelihoodConfiguration(), evaluator, labels, ::birdnetRowOfSessionLabelId)
        for (week in REFERENCE_WEEKS) {
            // A new estimator per week would also work; a week change must recompute on its own.
            val evaluateStartMs = SystemClock.elapsedRealtime()
            val picture = estimator.update(REFERENCE_SITE.copy(birdnetWeek = week.toUByte()), enabled = true)
            Log.i(LOG_TAG, "week $week evaluated in ${SystemClock.elapsedRealtime() - evaluateStartMs} ms")
            assertEquals(FieldRegionalCheckState.ACTIVE, picture.state)
            for (name in EXPECTED_LIKELY) assertEquals("$name week $week", FieldRegionalLikelihood.LIKELY, picture.likelihoodFor(sessionIdOf(name)))
            for (name in EXPECTED_UNLIKELY) assertEquals("$name week $week", FieldRegionalLikelihood.UNLIKELY, picture.likelihoodFor(sessionIdOf(name)))
            for (name in EXEMPT) assertEquals("$name week $week", FieldRegionalLikelihood.UNKNOWN, picture.likelihoodFor(sessionIdOf(name)))
        }
    }

    private companion object {
        const val LOG_TAG = "GeomodelOnDevice"
        /** Phase-zero site; the week is set per case. */
        val REFERENCE_SITE = FieldSessionRegion(44.987, -93.258, 1u)
        val REFERENCE_WEEKS = listOf(45, 48)
        val EXPECTED_LIKELY = listOf(
            "Turdus migratorius", "Haemorhous mexicanus", "Cardinalis cardinalis", "Passer domesticus", "Thryothorus ludovicianus", "Bubo virginianus",
        )
        val EXPECTED_UNLIKELY = listOf("Strix aluco", "Zosterops simplex", "Dendrocitta vagabunda", "Chordeiles minor")
        val EXEMPT = listOf("Homo sapiens", "Canis familiaris")
    }
}

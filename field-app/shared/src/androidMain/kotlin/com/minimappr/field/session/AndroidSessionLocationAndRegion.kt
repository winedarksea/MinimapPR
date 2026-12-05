package com.minimappr.field.session

import android.content.Context
import android.util.Log
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.classify.BirdnetGeomodelOnnxEvaluator
import com.minimappr.field.classify.BirdnetV3LabelTable
import com.minimappr.field.classify.FieldRegionalLikelihoodEstimator
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.classify.birdnetWeekOfYear
import com.minimappr.field.location.AndroidFieldLocationSource
import com.minimappr.field.location.FieldLocationFix
import com.minimappr.field.location.FieldLocationPermission
import com.minimappr.field.location.FieldLocationStatus
import com.minimappr.field.location.FieldSessionLocationTracker
import com.minimappr.field.location.FieldStoredLocationFix
import com.minimappr.field.location.fieldLocationPermission
import com.minimappr.field.models.FieldModelStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import java.time.LocalDate

/**
 * Device-preference inputs the service hands the runner (the runner itself
 * never reads the settings store, so a scripted run stays reproducible;
 * these only affect location and the UI-only regional flag).
 */
class FieldSessionLocationInputs(
    val storedFix: FieldStoredLocationFix?,
    val flagRegionallyUnusualSpecies: StateFlow<Boolean>,
    val persistFix: (FieldStoredLocationFix) -> Unit,
) {
    companion object {
        val NONE = FieldSessionLocationInputs(null, MutableStateFlow(false).asStateFlow()) { }
    }
}

/**
 * One run's location and regional likelihood: the platform location source,
 * the mesh gate ([FieldSessionLocationTracker]), and the geomodel-backed
 * [FieldRegionalPicture]. Denied permission is not an error: the run goes
 * on, nothing reaches the mesh, and the regional check uses the stored fix
 * (or reports NO_LOCATION).
 */
class AndroidSessionLocationAndRegion(
    private val context: Context,
    private val configuration: FieldAppConfiguration,
    private val inputs: FieldSessionLocationInputs,
    forwardToMesh: (fix: FieldLocationFix, fixMonotonicNanoseconds: Long) -> Boolean,
) {
    private val permission = fieldLocationPermission(context)
    val tracker = FieldSessionLocationTracker(
        configuration.location, inputs.storedFix, permission != FieldLocationPermission.NONE, inputs.persistFix, forwardToMesh,
    )
    val locationStatus: StateFlow<FieldLocationStatus> get() = tracker.status
    private var source: AndroidFieldLocationSource? = null
    private var evaluator: BirdnetGeomodelOnnxEvaluator? = null
    private var regionalJob: Job? = null
    private val mutableRegional = MutableStateFlow(FieldRegionalPicture.INACTIVE)
    val regional: StateFlow<FieldRegionalPicture> = mutableRegional.asStateFlow()

    /** After capture started (the device maps fix times through the capture anchor). */
    fun startLocation() {
        if (permission == FieldLocationPermission.NONE) {
            Log.i(LOG_TAG, "location not granted: run continues without fixes")
            return
        }
        source = AndroidFieldLocationSource(context, configuration.location, tracker::onFix).takeIf { it.start() }
    }

    /** Off the main thread, once the BirdNET labels are parsed (null labels: NO_MODEL). */
    fun startRegional(scope: CoroutineScope, modelStore: FieldModelStore, birdnetLabels: BirdnetV3LabelTable?) {
        val loaded = birdnetLabels?.let { BirdnetGeomodelOnnxEvaluator.loadOrNull(modelStore, it) }
        evaluator = loaded
        val estimator = FieldRegionalLikelihoodEstimator(configuration.regional, loaded, birdnetLabels, ::birdnetRowOfSessionLabelId)
        val weeks = flow {
            while (true) {
                val today = LocalDate.now()
                emit(birdnetWeekOfYear(today.monthValue, today.dayOfMonth))
                delay(configuration.regional.weekRecheckIntervalMilliseconds)
            }
        }.distinctUntilChanged()
        regionalJob = scope.launch(Dispatchers.Default) {
            combine(tracker.status, inputs.flagRegionallyUnusualSpecies, weeks) { status, enabled, week ->
                estimator.update(status.latestFix, week, enabled)
            }.collect { mutableRegional.value = it }
        }
    }

    fun stop() {
        source?.stop()
        source = null
        regionalJob?.cancel()
        regionalJob = null
        evaluator?.close()
        evaluator = null
    }

    private companion object {
        const val LOG_TAG = "FieldLocationRegion"
    }
}

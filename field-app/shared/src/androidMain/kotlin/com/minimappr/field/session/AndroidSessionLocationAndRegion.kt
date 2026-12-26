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
import com.minimappr.field.classify.hostSessionRegionFix
import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldSessionRegion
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
import kotlinx.coroutines.flow.Flow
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
 * these only affect location and the regional check).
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
 * How a run's regional check meets the session: the host (and solo) shares
 * its own fix as the session region ([publishSessionRegion], rounded by the
 * device); every phone evaluates the geomodel for the region it reads back
 * from the session settings ([sessionRegions]).
 */
class FieldSessionRegionLink(
    val publishesRegion: Boolean,
    /** May suspend until the run's device exists. */
    val publishSessionRegion: suspend (FieldSessionRegion?) -> Unit,
    /** Called only where [publishesRegion]: that phone's device sorts the session's detections into calls. */
    val applyUnlikelySpeciesOnHost: suspend (FieldRegionalPicture) -> Unit,
    val sessionRegions: Flow<FieldSessionRegion?>,
)

/**
 * One run's location and regional likelihood: the platform location source,
 * the mesh gate ([FieldSessionLocationTracker]), and the geomodel-backed
 * [FieldRegionalPicture] for the session region. Denied permission is not an
 * error: the run goes on, nothing reaches the mesh, and a host shares the
 * stored fix as the region (or none, and every phone reports NO_LOCATION).
 */
class AndroidSessionLocationAndRegion(
    private val context: Context,
    private val configuration: FieldAppConfiguration,
    private val inputs: FieldSessionLocationInputs,
    forwardToMesh: (fix: FieldLocationFix, fixMonotonicNanoseconds: Long) -> Boolean,
) {
    val tracker = FieldSessionLocationTracker(
        configuration.location, inputs.storedFix, fieldLocationPermission(context) != FieldLocationPermission.NONE, inputs.persistFix, forwardToMesh,
    )
    val locationStatus: StateFlow<FieldLocationStatus> get() = tracker.status
    private var source: AndroidFieldLocationSource? = null
    private var sourcePermission = FieldLocationPermission.NONE
    private var stopped = false
    private var evaluator: BirdnetGeomodelOnnxEvaluator? = null
    private var regionalJobs: List<Job> = emptyList()
    private val mutableRegional = MutableStateFlow(FieldRegionalPicture.INACTIVE)
    val regional: StateFlow<FieldRegionalPicture> = mutableRegional.asStateFlow()

    /**
     * After capture started (the device maps fix times through the capture
     * anchor), and again when location is allowed, or made precise, during
     * the run. Synchronized: the two callers are different threads.
     */
    @Synchronized
    fun startLocation() {
        if (stopped) return
        val permission = fieldLocationPermission(context)
        if (permission == FieldLocationPermission.NONE) {
            Log.i(LOG_TAG, "location not granted: run continues without fixes")
            return
        }
        tracker.onPermissionGranted()
        if (source != null && permission == sourcePermission) return
        source?.stop()
        sourcePermission = permission
        source = AndroidFieldLocationSource(context, configuration.location, tracker::onFix).takeIf { it.start() }
    }

    /**
     * Off the main thread, once the BirdNET labels are parsed (null labels:
     * NO_MODEL). The host's "Flag birds unusual here" switch decides for the
     * session: off, it shares no region, so no phone filters or flags.
     */
    fun startRegional(scope: CoroutineScope, modelStore: FieldModelStore, birdnetLabels: BirdnetV3LabelTable?, sessionLink: FieldSessionRegionLink) {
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
        val publishJob = if (sessionLink.publishesRegion) {
            scope.launch(Dispatchers.Default) {
                combine(tracker.status, inputs.flagRegionallyUnusualSpecies, weeks) { status, enabled, week ->
                    hostSessionRegionFix(status.latestFix, week, enabled)
                }.distinctUntilChanged().collect { hostFix ->
                    try {
                        sessionLink.publishSessionRegion(hostFix)
                    } catch (refused: FieldFfiException) {
                        // Only an invalid fix is refused; the session keeps its last region.
                        Log.w(LOG_TAG, "session region not published: ${refused.message}")
                    }
                }
            }
        } else {
            null
        }
        // A joiner's own switch does not apply: the host's region rules the session.
        val enabledHere = if (sessionLink.publishesRegion) inputs.flagRegionallyUnusualSpecies else MutableStateFlow(true)
        val estimateJob = scope.launch(Dispatchers.Default) {
            combine(sessionLink.sessionRegions.distinctUntilChanged(), enabledHere) { region, enabled ->
                estimator.update(region, enabled)
            }.collect { regional ->
                // Before this phone classifies with the list, so its own uncertain calls are already known to the host.
                if (sessionLink.publishesRegion) sessionLink.applyUnlikelySpeciesOnHost(regional)
                mutableRegional.value = regional
            }
        }
        regionalJobs = listOfNotNull(publishJob, estimateJob)
    }

    @Synchronized
    fun stop() {
        stopped = true
        source?.stop()
        source = null
        regionalJobs.forEach { it.cancel() }
        regionalJobs = emptyList()
        evaluator?.close()
        evaluator = null
    }

    private companion object {
        const val LOG_TAG = "FieldLocationRegion"
    }
}

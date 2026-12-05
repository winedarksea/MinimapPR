package com.minimappr.field.classify

import com.minimappr.field.FieldRegionalLikelihoodConfiguration
import com.minimappr.field.location.FieldStoredLocationFix
import kotlin.math.asin
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Whether a species is plausible at this phone's location and week. UI-only: nothing here reaches the mesh. */
enum class FieldRegionalLikelihood(val wireName: String) {
    LIKELY("likely"),
    UNLIKELY("unlikely"),

    /** Never flagged: exempt class, no geo entry, non-BirdNET label, or the check is not active. */
    UNKNOWN("unknown"),
}

/** Why the check is (not) flagging anything; drives the Settings status line and dumpsys. */
enum class FieldRegionalCheckState(val wireName: String) {
    ACTIVE("active"),
    DISABLED("disabled"),
    NO_LOCATION("no_location"),
    NO_MODEL("no_model"),
}

/** The BirdNET 48-week year: four weeks a month (days 1-7, 8-14, 15-21, 22-end), 1-based (geomodel `predict.py`). */
fun birdnetWeekOfYear(month: Int, dayOfMonth: Int): Int {
    require(month in 1..MONTHS_PER_YEAR && dayOfMonth in 1..MAXIMUM_DAY_OF_MONTH) { "invalid date $month-$dayOfMonth" }
    return BIRDNET_WEEKS_PER_MONTH * (month - 1) + min(BIRDNET_WEEKS_PER_MONTH - 1, (dayOfMonth - 1) / DAYS_PER_BIRDNET_WEEK) + 1
}

private const val MONTHS_PER_YEAR = 12
private const val MAXIMUM_DAY_OF_MONTH = 31
private const val BIRDNET_WEEKS_PER_MONTH = 4
private const val DAYS_PER_BIRDNET_WEEK = 7

/**
 * Geomodel occurrence for every BirdNET audio label row, at one place and
 * week. NaN marks a row with no geomodel entry (799 of 11,725 audio classes).
 */
fun interface FieldGeomodelOccurrenceSource {
    fun occurrencesByAudioRow(latitudeDegrees: Double, longitudeDegrees: Double, week: Int): FloatArray
}

/**
 * One computed regional picture. [likelihoodFor] takes session label ids
 * (`(space << 24) | row`): only BirdNET rows can be anything but UNKNOWN.
 */
class FieldRegionalPicture internal constructor(
    val state: FieldRegionalCheckState,
    val week: Int?,
    val occurrenceThreshold: Float,
    val fix: FieldStoredLocationFix?,
    /** Per audio row; NaN for no geo entry or an exempt class. Null unless [state] is ACTIVE. */
    private val occurrenceByAudioRow: FloatArray?,
    private val birdnetRowOf: (UInt) -> Int?,
) {
    fun occurrenceFor(sessionLabelId: UInt?): Float? {
        val occurrences = occurrenceByAudioRow ?: return null
        val row = sessionLabelId?.let(birdnetRowOf) ?: return null
        return occurrences.getOrNull(row)?.takeUnless { it.isNaN() }
    }

    fun likelihoodFor(sessionLabelId: UInt?): FieldRegionalLikelihood {
        val occurrence = occurrenceFor(sessionLabelId) ?: return FieldRegionalLikelihood.UNKNOWN
        return if (occurrence < occurrenceThreshold) FieldRegionalLikelihood.UNLIKELY else FieldRegionalLikelihood.LIKELY
    }

    companion object {
        /** Before a run computes anything: flags nothing. */
        val INACTIVE = FieldRegionalPicture(FieldRegionalCheckState.NO_MODEL, null, 0f, null, null) { null }
    }
}

/**
 * Builds [FieldRegionalPicture]s and runs the geomodel only when the week
 * changes or the fix moves more than `recomputeDistanceMeters` (the model
 * varies over tens of km; an approximate fix wanders by ~2 km). Exempt
 * classes are blanked once per computation, so lookups are an array read.
 * Not thread-safe: one caller (the run's regional coroutine).
 */
class FieldRegionalLikelihoodEstimator(
    private val configuration: FieldRegionalLikelihoodConfiguration,
    /** Null when the geomodel is missing or failed to load. */
    private val occurrenceSource: FieldGeomodelOccurrenceSource?,
    /** BirdNET audio label rows (taxon group and scientific name decide exemptions). */
    private val birdnetLabels: BirdnetV3LabelTable?,
    /** Session label id → BirdNET audio row; null for other label spaces. */
    private val birdnetRowOf: (UInt) -> Int?,
) {
    private var cached: FieldRegionalPicture? = null

    fun update(fix: FieldStoredLocationFix?, week: Int, enabled: Boolean): FieldRegionalPicture {
        val threshold = configuration.unlikelyOccurrenceThreshold
        fun inactive(state: FieldRegionalCheckState) = FieldRegionalPicture(state, week, threshold, fix, null, birdnetRowOf)
        if (!enabled) return inactive(FieldRegionalCheckState.DISABLED)
        if (occurrenceSource == null || birdnetLabels == null) return inactive(FieldRegionalCheckState.NO_MODEL)
        if (fix == null) return inactive(FieldRegionalCheckState.NO_LOCATION)
        val previous = cached
        val previousFix = previous?.fix
        if (previous != null && previousFix != null && previous.week == week &&
            greatCircleDistanceMeters(previousFix, fix) <= configuration.recomputeDistanceMeters
        ) {
            return previous
        }
        val occurrences = occurrenceSource.occurrencesByAudioRow(fix.latitudeDegrees, fix.longitudeDegrees, week)
        require(occurrences.size == birdnetLabels.size) { "geomodel mapped ${occurrences.size} rows for ${birdnetLabels.size} labels" }
        for (row in occurrences.indices) {
            val label = birdnetLabels[row]
            if (label.taxonGroup in configuration.exemptTaxonGroups || label.scientificName in configuration.exemptScientificNames) {
                occurrences[row] = Float.NaN
            }
        }
        return FieldRegionalPicture(FieldRegionalCheckState.ACTIVE, week, threshold, fix, occurrences, birdnetRowOf).also { cached = it }
    }
}

private const val EARTH_MEAN_RADIUS_METERS = 6_371_008.8
private const val DEGREES_TO_RADIANS = kotlin.math.PI / 180.0

/** Haversine distance; ample for a recompute gate. */
internal fun greatCircleDistanceMeters(from: FieldStoredLocationFix, to: FieldStoredLocationFix): Double {
    val fromLatitude = from.latitudeDegrees * DEGREES_TO_RADIANS
    val toLatitude = to.latitudeDegrees * DEGREES_TO_RADIANS
    val halfLatitudeDelta = (toLatitude - fromLatitude) / 2
    val halfLongitudeDelta = (to.longitudeDegrees - from.longitudeDegrees) * DEGREES_TO_RADIANS / 2
    val haversine = sin(halfLatitudeDelta) * sin(halfLatitudeDelta) +
        cos(fromLatitude) * cos(toLatitude) * sin(halfLongitudeDelta) * sin(halfLongitudeDelta)
    return 2 * EARTH_MEAN_RADIUS_METERS * asin(sqrt(haversine.coerceIn(0.0, 1.0)))
}

/** Session label id → BirdNET row through the FFI's label-space decoding. */
fun birdnetRowOfSessionLabelId(sessionLabelId: UInt): Int? = try {
    com.minimappr.field.ffi.decodeSessionLabelId(sessionLabelId)
        .takeIf { it.classifierModelId == FieldClassifierModelIds.BIRDNET }
        ?.row?.toInt()
} catch (unknownSpace: com.minimappr.field.ffi.FieldFfiException.InvalidArgument) {
    null
}

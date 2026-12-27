package com.minimappr.field.classify

import com.minimappr.field.FieldRegionalLikelihoodConfiguration
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.ffi.sessionLabelIds
import com.minimappr.field.location.FieldStoredLocationFix
import kotlin.math.min

/**
 * Whether a species is plausible in the session's region and week. Each phone
 * also uses it to rank unlikely, low-score BirdNET labels apart from the rest
 * ([FieldRegionalPicture.birdnetRowAdmission]).
 */
enum class FieldRegionalLikelihood(val wireName: String) {
    LIKELY("likely"),
    UNLIKELY("unlikely"),

    /** Never flagged: exempt class, no geo entry, non-BirdNET label, or the check is not active. */
    UNKNOWN("unknown"),
}

/**
 * What a call is marked with, from its classifier probability and its
 * species' likelihood here: never from how loud or clear the sound was.
 */
enum class FieldRegionalMark {
    NONE,

    /** Unlikely here, but the classifier is sure. */
    UNUSUAL,

    /** Unlikely here, and the classifier's score is low. */
    UNCERTAIN,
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
 * One computed regional picture for the session's region. [likelihoodFor]
 * takes session label ids (`(space << 24) | row`): only BirdNET rows can be
 * anything but UNKNOWN.
 */
class FieldRegionalPicture internal constructor(
    val state: FieldRegionalCheckState,
    val week: Int?,
    val occurrenceThreshold: Float,
    /** From this score an unlikely species is [FieldRegionalMark.UNUSUAL], below it [FieldRegionalMark.UNCERTAIN]. */
    val unusualSpeciesReportScore: Float,
    /** The host's coarse region the geomodel ran for (null unless published). */
    val region: FieldSessionRegion?,
    /** Per audio row; NaN for no geo entry or an exempt class. Null unless [state] is ACTIVE. */
    private val occurrenceByAudioRow: FloatArray?,
    private val birdnetRowOf: (UInt) -> Int?,
    private val sessionLabelIdsOfBirdnetRows: (List<UInt>) -> List<UInt> = { rows -> sessionLabelIds(FieldClassifierModelIds.BIRDNET, rows) },
) {
    fun occurrenceFor(sessionLabelId: UInt?): Float? {
        val row = sessionLabelId?.let(birdnetRowOf) ?: return null
        return occurrenceForBirdnetRow(row)
    }

    private fun occurrenceForBirdnetRow(row: Int): Float? = occurrenceByAudioRow?.getOrNull(row)?.takeUnless { it.isNaN() }

    fun likelihoodFor(sessionLabelId: UInt?): FieldRegionalLikelihood {
        val occurrence = occurrenceFor(sessionLabelId) ?: return FieldRegionalLikelihood.UNKNOWN
        return if (occurrence < occurrenceThreshold) FieldRegionalLikelihood.UNLIKELY else FieldRegionalLikelihood.LIKELY
    }

    /**
     * The one rule for every mark (headline, notification, lists). A call
     * without a score cannot be called low, so it is at most unusual.
     * [markedUnlikelyByAPhone]: `FieldPictureCall.regionallyUnlikely`, all a
     * phone without the model has to go by.
     */
    fun markFor(sessionLabelId: UInt?, score: Float?, markedUnlikelyByAPhone: Boolean): FieldRegionalMark = when {
        !markedUnlikelyByAPhone && likelihoodFor(sessionLabelId) != FieldRegionalLikelihood.UNLIKELY -> FieldRegionalMark.NONE
        score != null && score < unusualSpeciesReportScore -> FieldRegionalMark.UNCERTAIN
        else -> FieldRegionalMark.UNUSUAL
    }

    /** Session label ids of every species unlikely here (thousands); empty while the check is not active. Never under a lock capture needs. */
    fun unlikelySpeciesLabelIds(): List<UInt> {
        val occurrences = occurrenceByAudioRow ?: return emptyList()
        return sessionLabelIdsOfBirdnetRows(occurrences.indices.filter { occurrences[it] < occurrenceThreshold }.map(Int::toUInt))
    }

    /**
     * BirdNET rows ranked as ordinary detections: all but the ones
     * [markFor] would call uncertain, which are ranked apart. Exempt
     * classes, rows without a geo entry and an inactive check admit everything.
     */
    fun birdnetRowAdmission(): FieldSpeciesRowAdmission {
        if (occurrenceByAudioRow == null) return FieldSpeciesRowAdmission.ALL
        return FieldSpeciesRowAdmission { row, score ->
            val occurrence = occurrenceForBirdnetRow(row)
            occurrence == null || occurrence >= occurrenceThreshold || score >= unusualSpeciesReportScore
        }
    }

    companion object {
        /** Before a run computes anything: only another phone's mark flags. */
        val INACTIVE = FieldRegionalPicture(FieldRegionalCheckState.NO_MODEL, null, 0f, FieldRegionalLikelihoodConfiguration().unusualSpeciesReportScore, null, null, { null })
    }
}

/**
 * Builds [FieldRegionalPicture]s for the session region every phone reads
 * from the host's settings, so all phones share one list (a joiner without
 * a fix of its own included). The geomodel runs only when that region
 * changes (the host already rounds it and moves it rarely). Exempt classes
 * are blanked once per computation, so lookups are an array read.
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

    /**
     * [sessionRegion]: the host's published region (null: none yet, or the
     * host does not flag unusual species). [enabled]: false only when this
     * phone itself turned flagging off as the host.
     */
    fun update(sessionRegion: FieldSessionRegion?, enabled: Boolean): FieldRegionalPicture {
        val threshold = configuration.unlikelyOccurrenceThreshold
        fun inactive(state: FieldRegionalCheckState) = FieldRegionalPicture(state, sessionRegion?.birdnetWeek?.toInt(), threshold, configuration.unusualSpeciesReportScore, sessionRegion, null, birdnetRowOf)
        if (!enabled) return inactive(FieldRegionalCheckState.DISABLED)
        if (occurrenceSource == null || birdnetLabels == null) return inactive(FieldRegionalCheckState.NO_MODEL)
        if (sessionRegion == null) return inactive(FieldRegionalCheckState.NO_LOCATION)
        cached?.takeIf { it.region == sessionRegion }?.let { return it }
        val week = sessionRegion.birdnetWeek.toInt()
        val occurrences = occurrenceSource.occurrencesByAudioRow(sessionRegion.latitudeDegrees, sessionRegion.longitudeDegrees, week)
        require(occurrences.size == birdnetLabels.size) { "geomodel mapped ${occurrences.size} rows for ${birdnetLabels.size} labels" }
        for (row in occurrences.indices) {
            val label = birdnetLabels[row]
            if (label.taxonGroup in configuration.exemptTaxonGroups || label.scientificName in configuration.exemptScientificNames) {
                occurrences[row] = Float.NaN
            }
        }
        return FieldRegionalPicture(FieldRegionalCheckState.ACTIVE, week, threshold, configuration.unusualSpeciesReportScore, sessionRegion, occurrences, birdnetRowOf).also { cached = it }
    }
}

/**
 * The host's own fix as `FieldMeshDevice.publishSessionRegion` takes it
 * (the device rounds it): null withdraws the session region, when the host
 * has no fix or its "Flag birds unusual here" switch is off.
 */
fun hostSessionRegionFix(fix: FieldStoredLocationFix?, week: Int, flaggingEnabled: Boolean): FieldSessionRegion? {
    if (!flaggingEnabled || fix == null) return null
    return FieldSessionRegion(fix.latitudeDegrees, fix.longitudeDegrees, week.toUByte())
}

/** Session label id → BirdNET row through the FFI's label-space decoding. */
fun birdnetRowOfSessionLabelId(sessionLabelId: UInt): Int? = try {
    com.minimappr.field.ffi.decodeSessionLabelId(sessionLabelId)
        .takeIf { it.classifierModelId == FieldClassifierModelIds.BIRDNET }
        ?.row?.toInt()
} catch (unknownSpace: com.minimappr.field.ffi.FieldFfiException.InvalidArgument) {
    null
}

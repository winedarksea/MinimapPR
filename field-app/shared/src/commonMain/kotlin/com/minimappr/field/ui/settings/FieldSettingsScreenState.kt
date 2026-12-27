package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.models.FieldModelLicence
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.math.roundToInt

/**
 * Everything the Settings screen draws, already resolved: the composables
 * only render this and send [FieldSettingsIntent]s back. Built by
 * [FieldSettingsScreenStateBuilder].
 */
data class FieldSettingsScreenState(
    val phone: FieldSettingsPhoneSectionState,
    val soundCategories: FieldSettingsSoundCategoriesSectionState,
    val chirps: FieldSettingsChirpsSectionState,
    val connection: FieldSettingsConnectionSectionState,
    val about: FieldSettingsAboutSectionState,
    /** True in a session this phone joined: session-wide values come from the host and are read-only. */
    val sessionSettingsAreHostControlled: Boolean,
    /** Why Back did not leave: a typed value that cannot be saved. */
    val notSavedOnLeaving: String? = null,
)

/** Who decides the session-wide settings (chirps, sound categories, chain) while Settings is open. */
sealed interface FieldSettingsSessionAuthority {
    /** Not in a session: this phone's saved values apply to the next one and are editable. */
    data object ThisPhone : FieldSettingsSessionAuthority

    /**
     * Hosting or listening solo: this phone's saved values are editable but
     * the running session keeps what it started with (the live settings
     * update is not wired), so edits are marked "Applies next session".
     */
    data object ThisPhoneInSession : FieldSettingsSessionAuthority

    /** Joined a session: the host's values apply. [hostValues] is null until the host's settings arrive. */
    data class Host(val hostValues: FieldHostSessionValues?) : FieldSettingsSessionAuthority
}

/**
 * The host's session-wide values as a joiner sees them (from R2's
 * `session_settings()`). The wire carries model ids and thresholds, not chain
 * JSON, so integration maps them onto [ClassifierChainMemberSummary] rows.
 */
data class FieldHostSessionValues(
    val scheduleMode: FieldChirpScheduleMode,
    val periodicRoundIntervalMs: Long,
    val waveformKind: FieldChirpWaveformKind,
    val bandLowHz: Double,
    val bandHighHz: Double,
    val airTemperatureC: Double,
    val classifierMembers: List<ClassifierChainMemberSummary>,
    val reportableSoundCategories: List<FieldReportableSoundCategory>,
)

/** A numeric slider: current value, both ends and the step, all in the setting's own unit. */
data class FieldSettingsSliderRange(val minimum: Double, val maximum: Double, val step: Double) {
    /** Compose `Slider.steps` = interior stop count. Rounded, not truncated: 0.9 / 0.05 is 17.999... in binary. */
    val interiorStepCount: Int get() = (((maximum - minimum) / step).roundToInt() - 1).coerceAtLeast(0)
}

data class FieldSettingsPhoneSectionState(
    /** What the name field shows (the draft while typing, else the saved name). */
    val phoneNameText: String,
    val phoneNameMaximumCharacters: Int,
    val phoneNameProblem: String?,
    val flagRegionallyUnusualSpecies: Boolean,
    /** Why flagging is or is not happening (location age, missing model). */
    val regionalStatusText: String,
)

/** What the session reports; the models each category needs are listed under it. */
data class FieldSettingsSoundCategoriesSectionState(
    val categories: List<FieldSettingsSoundCategoryRow>,
    /** Set when the chain JSON could not be read; categories then list no models. */
    val chainProblem: String?,
    /** Inline problem from the last rejected selection (e.g. none left). */
    val selectionProblem: String?,
    /** Joined a session but the host's settings have not arrived yet. */
    val waitingForHostSettings: Boolean,
    val readOnly: Boolean,
    /** Hosting or solo: an edit here starts with the next session. */
    val editsApplyNextSession: Boolean,
    val totalBytesUsedOnDeviceText: String,
)

/** One reportable sound category behind one switch, with the chain members it runs. */
data class FieldSettingsSoundCategoryRow(
    val category: FieldReportableSoundCategory,
    val title: String,
    /** What it listens for; for an experimental category, says so. */
    val supportingText: String,
    val experimental: Boolean,
    val switchedOn: Boolean,
    val switchEditable: Boolean,
    /** In chain order; a model shared by two categories is listed under both. */
    val members: List<FieldSettingsModelMemberRow>,
)

data class FieldSettingsModelMemberRow(
    val memberId: String,
    /** The selected categories run this model (the saved chain's own switch is not consulted). */
    val runsWithSelectedCategories: Boolean,
    val displayName: String,
    val minimumConfidence: Double,
    val thresholdRange: FieldSettingsSliderRange,
    val thresholdEditable: Boolean,
    /** Download or on-phone size, e.g. "72.3 MB"; null when unknown. */
    val sizeText: String?,
    val stateLabel: FieldModelStateLabel,
    /** "Bundled with the app" / "Downloaded" / "Copied onto the phone"; null until a copy is ready. */
    val sourceText: String?,
    /** Null when this build has no manifest for the member (a chain from a newer server). */
    val licence: FieldModelLicence?,
    val availableActions: Set<FieldModelAction>,
    val problem: String?,
)

enum class FieldModelAction { DOWNLOAD, CANCEL_DOWNLOAD, DELETE }

enum class FieldModelStateKind {
    READY,
    DOWNLOAD_AVAILABLE,
    DOWNLOADING,
    WAITING_FOR_NETWORK,
    VERIFYING,
    NOT_AVAILABLE_ON_THIS_PHONE,
    FAILED,
}

data class FieldModelStateLabel(val kind: FieldModelStateKind, val text: String, val tone: FieldStatusTone)

data class FieldSettingsChirpsSectionState(
    /** Session-wide controls (schedule, interval, temperature, band, waveform) are read-only. */
    val sessionValuesReadOnly: Boolean,
    /** Hosting or solo: session-wide edits start with the next session (volume is per phone and applies now). */
    val sessionEditsApplyNextSession: Boolean,
    val waitingForHostSettings: Boolean,
    val scheduleMode: FieldChirpScheduleMode,
    val periodicRoundIntervalMs: Long,
    val periodicRoundIntervalRangeMs: FieldSettingsSliderRange,
    /** Per-phone, so editable even when the host controls the rest. */
    val chirpPeakDbfs: Double,
    val chirpPeakRangeDbfs: FieldSettingsSliderRange,
    val airTemperatureC: Double,
    val airTemperatureRangeC: FieldSettingsSliderRange,
    val waveformKind: FieldChirpWaveformKind,
    val bandLowHz: Double,
    val bandHighHz: Double,
    val bandRangeHz: FieldSettingsSliderRange,
    val advancedExpanded: Boolean,
    val problems: Map<FieldSettingsInlineProblemKey, String>,
)

data class FieldSettingsConnectionSectionState(
    /** What the relay field shows; empty = none set. */
    val relayAddressText: String,
    val allowModelDownloadOnMobileData: Boolean,
    val advancedExpanded: Boolean,
    val relayAddressProblem: String?,
)

data class FieldSettingsAboutSectionState(
    val appVersionText: String,
    val modelLicences: List<FieldSettingsModelLicenceRow>,
    val libraryNotices: List<FieldBundledLibraryNotice>,
)

data class FieldSettingsModelLicenceRow(val memberId: String, val displayName: String, val licence: FieldModelLicence)

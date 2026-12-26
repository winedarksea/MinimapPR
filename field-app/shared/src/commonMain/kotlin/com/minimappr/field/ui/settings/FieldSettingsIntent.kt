package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.settings.FieldSettingField

/** Everything the user can do on the Settings screen. Session-wide intents are ignored while the host controls them. */
sealed interface FieldSettingsIntent {
    /** Typing; kept as a draft (capped at the name limit) until [CommitPhoneName]. */
    data class EditPhoneName(val text: String) : FieldSettingsIntent
    data object CommitPhoneName : FieldSettingsIntent
    data class SetFlagRegionallyUnusualSpecies(val enabled: Boolean) : FieldSettingsIntent

    /** One switch per reportable category; the chain members it needs follow. */
    data class SetSoundCategoryEnabled(val category: FieldReportableSoundCategory, val enabled: Boolean) : FieldSettingsIntent
    data class SetMemberMinimumConfidence(val memberId: String, val minimumConfidence: Double) : FieldSettingsIntent

    data class StartModelDownload(val memberId: String) : FieldSettingsIntent
    data class CancelModelDownload(val memberId: String) : FieldSettingsIntent
    data class DeleteModel(val memberId: String) : FieldSettingsIntent

    data class SetScheduleMode(val scheduleMode: FieldChirpScheduleMode) : FieldSettingsIntent
    data class SetPeriodicRoundIntervalMs(val intervalMs: Long) : FieldSettingsIntent
    data class SetChirpPeakDbfs(val peakDbfs: Double) : FieldSettingsIntent
    data class SetAirTemperatureC(val airTemperatureC: Double) : FieldSettingsIntent
    data class SetChirpBand(val bandLowHz: Double, val bandHighHz: Double) : FieldSettingsIntent
    data class SetWaveformKind(val waveformKind: FieldChirpWaveformKind) : FieldSettingsIntent
    data class SetChirpAdvancedExpanded(val expanded: Boolean) : FieldSettingsIntent

    data class EditRelayAddress(val text: String) : FieldSettingsIntent
    /** Saves the draft; blank = no relay (Wi-Fi sessions only). */
    data object CommitRelayAddress : FieldSettingsIntent
    data class SetAllowModelDownloadOnMobileData(val allowed: Boolean) : FieldSettingsIntent
    data class SetConnectionAdvancedExpanded(val expanded: Boolean) : FieldSettingsIntent
}

/** Where an inline problem is drawn: under a settings control, or under a chain member / group row. */
sealed interface FieldSettingsInlineProblemKey {
    data class Setting(val field: FieldSettingField) : FieldSettingsInlineProblemKey
    data class ChainMember(val memberId: String) : FieldSettingsInlineProblemKey
}

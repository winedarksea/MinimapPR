package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.settings.FieldSettingField

/** Stable test tags for the Settings screen (Wave 4 Compose UI tests). */
object FieldSettingsTestTags {
    const val SCREEN = "settings-screen"
    const val BACK = "settings-back"
    const val NOT_SAVED_ON_LEAVING = "settings-not-saved-on-leaving"

    const val SECTION_PHONE = "settings-section-phone"
    const val SECTION_SOUND_CATEGORIES = "settings-section-sound-categories"
    const val SECTION_CHIRPS = "settings-section-chirps"
    const val SECTION_CONNECTION = "settings-section-connection"
    const val SECTION_ABOUT = "settings-section-about"

    const val PHONE_NAME_FIELD = "settings-phone-name"

    /** "Set by host" chip on the sound-categories and Chirps sections in a joined session. */
    const val SOUND_CATEGORIES_SET_BY_HOST = "settings-sound-categories-set-by-host"
    const val CHIRPS_SET_BY_HOST = "settings-chirps-set-by-host"
    const val SOUND_CATEGORIES_WAITING_FOR_HOST = "settings-sound-categories-waiting-for-host"
    const val CHIRPS_WAITING_FOR_HOST = "settings-chirps-waiting-for-host"
    const val MODELS_CHAIN_PROBLEM = "settings-models-chain-problem"
    const val SOUND_CATEGORIES_SELECTION_PROBLEM = "settings-sound-categories-selection-problem"

    /** "Applies next session" chip while hosting or solo. */
    const val SOUND_CATEGORIES_APPLY_NEXT_SESSION = "settings-sound-categories-apply-next-session"
    const val CHIRPS_APPLY_NEXT_SESSION = "settings-chirps-apply-next-session"

    fun soundCategory(category: FieldReportableSoundCategory) = "settings-sound-category-${category.name.lowercase()}"
    fun soundCategorySwitch(category: FieldReportableSoundCategory) = "settings-sound-category-switch-${category.name.lowercase()}"
    fun modelMember(memberId: String) = "settings-model-member-$memberId"

    /** A [com.minimappr.field.ui.components.FieldStatusChip]; its tone marker is `toneMarkerTag(this, tone)`. */
    fun modelMemberState(memberId: String) = "settings-model-state-$memberId"
    fun modelMemberThreshold(memberId: String) = "settings-model-threshold-$memberId"
    fun modelAction(memberId: String, action: FieldModelAction) = "settings-model-action-$memberId-${action.name.lowercase()}"

    /** Inline problem under a chain member or group row. */
    fun chainMemberProblem(memberId: String) = "settings-problem-member-$memberId"

    /** Inline problem under a settings control. */
    fun settingProblem(field: FieldSettingField) = "settings-problem-${field.name.lowercase()}"

    fun scheduleModeChoice(mode: FieldChirpScheduleMode) = "settings-schedule-${mode.name.lowercase()}"
    const val ROUND_INTERVAL_SLIDER = "settings-round-interval"
    const val CHIRP_PEAK_SLIDER = "settings-chirp-peak"
    const val AIR_TEMPERATURE_SLIDER = "settings-air-temperature"
    const val CHIRP_ADVANCED_TOGGLE = "settings-chirp-advanced"
    const val CHIRP_BAND_SLIDER = "settings-chirp-band"
    fun waveformKindChoice(kind: FieldChirpWaveformKind) = "settings-waveform-${kind.name.lowercase()}"

    const val ALLOW_MOBILE_DATA_SWITCH = "settings-allow-mobile-data"
    const val FLAG_UNUSUAL_SPECIES_SWITCH = "settings-flag-unusual-species"
    const val CONNECTION_ADVANCED_TOGGLE = "settings-connection-advanced"
    const val RELAY_ADDRESS_FIELD = "settings-relay-address"

    const val APP_VERSION = "settings-app-version"
    const val DEVELOPER_CHIRP_LAB = "settings-developer-chirp-lab"
    const val DEVELOPER_SYNC_STATUS = "settings-developer-sync-status"
    fun licenceTextToggle(kind: FieldOpenSourceLicenceKind) = "settings-licence-text-${kind.name.lowercase()}"
}

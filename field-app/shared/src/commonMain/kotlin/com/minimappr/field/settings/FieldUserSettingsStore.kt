package com.minimappr.field.settings

import kotlinx.coroutines.flow.StateFlow

/**
 * Persisted user settings. [settings] always holds the last saved value;
 * [update] validates the whole transformed value and saves it only when
 * there are no violations, so a rejected edit never leaves partial changes.
 */
interface FieldUserSettingsStore {
    val settings: StateFlow<FieldUserSettings>

    suspend fun update(transform: (FieldUserSettings) -> FieldUserSettings): FieldSettingsUpdateResult
}

sealed interface FieldSettingsUpdateResult {
    data class Applied(val newSettings: FieldUserSettings) : FieldSettingsUpdateResult

    /** Nothing was saved; the store still holds the previous settings. */
    data class Rejected(val violations: List<FieldSettingViolation>) : FieldSettingsUpdateResult
}

/** One field-level problem, so the Settings screen can mark the offending control. */
data class FieldSettingViolation(val field: FieldSettingField, val detail: String)

enum class FieldSettingField {
    SCHEDULE_MODE,
    PERIODIC_ROUND_INTERVAL_MS,
    SCHEDULE_LEAD_TIME_MS,
    SLOT_DURATION_MS,
    /** Not user-editable; reported if a base tuning ever carries an invalid value. */
    COARSE_SCHEDULE_UNCERTAINTY_MS,
    WAVEFORM_BAND,
    WAVEFORM_DURATION,
    AIR_TEMPERATURE_C,
    CLASSIFIER_CHAIN_JSON,
    REPORTABLE_SOUND_CATEGORIES,
    PHONE_NAME,
    CHIRP_PEAK_DBFS,
    CHIRP_OUTPUT_CHANNEL,
    CAPTURE_SOURCE,
    RELAY_URL,
}

suspend fun FieldUserSettingsStore.updateSessionPreferences(
    transform: (FieldSessionPreferences) -> FieldSessionPreferences,
): FieldSettingsUpdateResult = update { current -> current.copy(session = transform(current.session)) }

suspend fun FieldUserSettingsStore.updateDevicePreferences(
    transform: (FieldDevicePreferences) -> FieldDevicePreferences,
): FieldSettingsUpdateResult = update { current -> current.copy(device = transform(current.device)) }

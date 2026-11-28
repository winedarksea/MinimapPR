package com.minimappr.field.settings

/**
 * Whole-settings validation plus the limits the Settings screen draws its
 * controls from. Wave 2 backs this with the Rust `validate_field_mesh_tuning`
 * and `field_mesh_tuning_limits()`, so the phone and the mesh agree on what
 * is valid; [MirroredRustLimitsFieldSettingsValidator] stands in until then.
 */
interface FieldSettingsValidator {
    val limits: FieldSettingsLimits

    /** Empty = valid. */
    fun validate(settings: FieldUserSettings): List<FieldSettingViolation>
}

/** Bounds for the editable numeric settings; null = no bound on that side. */
data class FieldSettingsLimits(
    val periodicRoundIntervalMinimumMs: Long,
    val airTemperatureMinimumC: Double,
    val airTemperatureMaximumC: Double,
    val chirpDurationMinimumS: Double,
    val chirpDurationMaximumS: Double,
    /** The band must sit strictly inside (0, this) Hz. */
    val chirpBandUpperExclusiveHz: Double,
    val chirpPeakMaximumDbfs: Double,
    val phoneNameMaximumCharacters: Int,
)

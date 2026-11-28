package com.minimappr.field.settings

import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.ffi.FieldMeshTuning
import com.minimappr.field.ffi.FieldMeshTuningField
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.ffi.fieldMeshTuningLimits
import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.validateFieldMeshTuning

/**
 * Validation owned by Rust (`validate_field_mesh_tuning`,
 * `field_mesh_tuning_limits()`, `parse_field_phone_classifier_chain`), so the
 * phone's Settings and the mesh agree on what is valid, plus the Kotlin-only
 * checks Rust never sees.
 */
class RustBackedFieldSettingsValidator(
    private val identityConfiguration: FieldIdentityConfiguration,
    /** Supplies values the user cannot set (e.g. coarse schedule uncertainty). */
    private val baseTuning: FieldMeshTuning = defaultFieldMeshTuning(),
) : FieldSettingsValidator {
    override val limits: FieldSettingsLimits = fieldMeshTuningLimits().let { rustLimits ->
        FieldSettingsLimits(
            periodicRoundIntervalMinimumMs = rustLimits.periodicRoundIntervalMinimumMs.toLong(),
            airTemperatureMinimumC = rustLimits.airTemperatureMinimumC,
            airTemperatureMaximumC = rustLimits.airTemperatureMaximumC,
            chirpDurationMinimumS = rustLimits.chirpDurationMinimumS,
            chirpDurationMaximumS = rustLimits.chirpDurationMaximumS,
            chirpBandUpperExclusiveHz = rustLimits.chirpBandUpperExclusiveHz,
            chirpPeakMaximumDbfs = rustLimits.chirpPeakMaximumDbfs,
            phoneNameMaximumCharacters = identityConfiguration.phoneNameMaximumCharacters,
        )
    }

    override fun validate(settings: FieldUserSettings): List<FieldSettingViolation> {
        val kotlinOwnedViolations = FieldKotlinOwnedSettingsChecks.violations(settings, identityConfiguration)
        // Negative durations would wrap to huge u64 values in Rust; the Kotlin check already names them.
        val meshTuningViolations = if (kotlinOwnedViolations.any { it.field in UNSIGNED_DURATION_FIELDS }) {
            emptyList()
        } else {
            validateFieldMeshTuning(settings.toFieldMeshTuning(baseTuning)).map { violation ->
                FieldSettingViolation(violation.field.toFieldSettingField(), violation.detail)
            }
        }
        return kotlinOwnedViolations + meshTuningViolations + classifierChainViolations(settings)
    }

    private fun classifierChainViolations(settings: FieldUserSettings): List<FieldSettingViolation> {
        val chainJson = settings.session.classifierChainJson
        if (chainJson.isBlank()) return emptyList()
        return try {
            parseFieldPhoneClassifierChain(chainJson)
            emptyList()
        } catch (failure: FieldFfiException) {
            listOf(FieldSettingViolation(FieldSettingField.CLASSIFIER_CHAIN_JSON, failure.message ?: failure.toString()))
        }
    }

    private companion object {
        val UNSIGNED_DURATION_FIELDS = setOf(
            FieldSettingField.PERIODIC_ROUND_INTERVAL_MS,
            FieldSettingField.SCHEDULE_LEAD_TIME_MS,
            FieldSettingField.SLOT_DURATION_MS,
        )
    }
}

private fun FieldMeshTuningField.toFieldSettingField(): FieldSettingField = when (this) {
    FieldMeshTuningField.PERIODIC_ROUND_INTERVAL_MS -> FieldSettingField.PERIODIC_ROUND_INTERVAL_MS
    FieldMeshTuningField.SCHEDULE_LEAD_TIME_MS -> FieldSettingField.SCHEDULE_LEAD_TIME_MS
    FieldMeshTuningField.SLOT_DURATION_MS -> FieldSettingField.SLOT_DURATION_MS
    FieldMeshTuningField.COARSE_SCHEDULE_UNCERTAINTY_MS -> FieldSettingField.COARSE_SCHEDULE_UNCERTAINTY_MS
    FieldMeshTuningField.WAVEFORM_BAND -> FieldSettingField.WAVEFORM_BAND
    FieldMeshTuningField.WAVEFORM_DURATION -> FieldSettingField.WAVEFORM_DURATION
    FieldMeshTuningField.AIR_TEMPERATURE_C -> FieldSettingField.AIR_TEMPERATURE_C
    FieldMeshTuningField.CHIRP_PEAK_DBFS -> FieldSettingField.CHIRP_PEAK_DBFS
}

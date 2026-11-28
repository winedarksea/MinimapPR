package com.minimappr.field.settings

import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldMeshTuning
import com.minimappr.field.ffi.defaultFieldMeshTuning
import kotlin.math.ceil

/**
 * TEMPORARY — replace with the Rust-backed validator once Wave 2 (R2) exports
 * `validate_field_mesh_tuning` and `field_mesh_tuning_limits()`.
 *
 * Mirrors, by hand, `FieldMeshTuning::validate` (minimappr-ffi
 * `mesh_tuning.rs`) and `validate_waveform_spec` (`chirp_waveforms.rs`) as of
 * 2026-11-28. Unlike Rust it reports every violation, not just the first.
 */
class MirroredRustLimitsFieldSettingsValidator(
    private val identityConfiguration: FieldIdentityConfiguration,
    /** Supplies values the user cannot set (coarse schedule uncertainty). */
    private val baseTuning: FieldMeshTuning = defaultFieldMeshTuning(),
) : FieldSettingsValidator {
    override val limits = FieldSettingsLimits(
        periodicRoundIntervalMinimumMs = MirroredRustTuningLimits.MINIMUM_PERIODIC_INTERVAL_MS,
        airTemperatureMinimumC = MirroredRustTuningLimits.MINIMUM_AIR_TEMPERATURE_C,
        airTemperatureMaximumC = MirroredRustTuningLimits.MAXIMUM_AIR_TEMPERATURE_C,
        chirpDurationMinimumS = MirroredRustTuningLimits.MINIMUM_CHIRP_DURATION_S,
        chirpDurationMaximumS = MirroredRustTuningLimits.MAXIMUM_CHIRP_DURATION_S,
        chirpBandUpperExclusiveHz = MirroredRustTuningLimits.NYQUIST_HZ,
        chirpPeakMaximumDbfs = MirroredRustTuningLimits.MAXIMUM_PEAK_DBFS,
        phoneNameMaximumCharacters = identityConfiguration.phoneNameMaximumCharacters,
    )

    override fun validate(settings: FieldUserSettings): List<FieldSettingViolation> =
        FieldKotlinOwnedSettingsChecks.violations(settings, identityConfiguration) + meshTuningViolations(settings)

    private fun meshTuningViolations(settings: FieldUserSettings): List<FieldSettingViolation> = buildList {
        val session = settings.session
        val waveform = session.waveform
        val bandIsValid = waveform.bandLowHz.isFinite() && waveform.bandHighHz.isFinite() &&
            waveform.bandLowHz > 0.0 && waveform.bandHighHz > waveform.bandLowHz && waveform.bandHighHz < limits.chirpBandUpperExclusiveHz
        if (!bandIsValid) {
            add(FieldSettingViolation(FieldSettingField.WAVEFORM_BAND,
                "chirp band ${waveform.bandLowHz}..${waveform.bandHighHz} Hz must sit inside (0, ${limits.chirpBandUpperExclusiveHz}) Hz"))
        }
        if (waveform.durationS !in limits.chirpDurationMinimumS..limits.chirpDurationMaximumS) {
            add(FieldSettingViolation(FieldSettingField.WAVEFORM_DURATION,
                "chirp duration ${waveform.durationS} s outside ${limits.chirpDurationMinimumS}..${limits.chirpDurationMaximumS} s"))
        }
        if (session.airTemperatureC !in limits.airTemperatureMinimumC..limits.airTemperatureMaximumC) {
            add(FieldSettingViolation(FieldSettingField.AIR_TEMPERATURE_C, "air temperature ${session.airTemperatureC} °C out of range"))
        }
        val chirpMilliseconds = ceil(waveform.durationS * MILLISECONDS_PER_SECOND).toLong()
        val coarseUncertaintyMs = baseTuning.coarseScheduleUncertaintyMs.toLong()
        if (session.slotDurationMs >= 0 && session.slotDurationMs <= chirpMilliseconds + 2 * coarseUncertaintyMs) {
            add(FieldSettingViolation(FieldSettingField.SLOT_DURATION_MS,
                "slot ${session.slotDurationMs} ms leaves no flight time after a $chirpMilliseconds ms chirp and ±$coarseUncertaintyMs ms uncertainty"))
        }
        if (session.scheduleMode == FieldChirpScheduleMode.PERIODIC && session.periodicRoundIntervalMs >= 0 &&
            session.periodicRoundIntervalMs < limits.periodicRoundIntervalMinimumMs
        ) {
            add(FieldSettingViolation(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS,
                "periodic interval below ${limits.periodicRoundIntervalMinimumMs} ms"))
        }
        val peakDbfs = settings.device.chirpPeakDbfs
        if (!peakDbfs.isFinite() || peakDbfs > limits.chirpPeakMaximumDbfs) {
            add(FieldSettingViolation(FieldSettingField.CHIRP_PEAK_DBFS, "chirp peak $peakDbfs dBFS must be <= ${limits.chirpPeakMaximumDbfs}"))
        }
    }

    private companion object {
        const val MILLISECONDS_PER_SECOND = 1_000.0
    }
}

/** Copies of the Rust constants; same names as in `mesh_tuning.rs` / `chirp_waveforms.rs`. */
private object MirroredRustTuningLimits {
    const val MINIMUM_PERIODIC_INTERVAL_MS = 2_000L
    const val MINIMUM_AIR_TEMPERATURE_C = -40.0
    const val MAXIMUM_AIR_TEMPERATURE_C = 60.0
    const val MINIMUM_CHIRP_DURATION_S = 0.005
    const val MAXIMUM_CHIRP_DURATION_S = 0.2
    const val NYQUIST_HZ = 24_000.0
    const val MAXIMUM_PEAK_DBFS = 0.0
}

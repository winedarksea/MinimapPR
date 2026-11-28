//! What a `FieldMeshTuning` may hold (FFI v6): the limits the Settings
//! screen draws its controls from and the validator that reports every
//! violation, so the phone and the mesh agree on what is valid.
//! `FieldMeshTuning::validate` (device construction) refuses on the first.
//!
//! The ms maxima keep every value inside the `SessionSettings` wire record
//! (u16 / u32 milliseconds) with room to spare.

use crate::chirp_waveforms::{MAXIMUM_CHIRP_DURATION_S, MAXIMUM_PEAK_DBFS, MINIMUM_CHIRP_DURATION_S, NYQUIST_HZ};
use crate::mesh_tuning::{FieldChirpScheduleMode, FieldMeshTuning};

const MILLISECONDS_PER_SECOND: f64 = 1_000.0;

/// Bounds for every editable tuning value. The slot also has a relational
/// rule: it must exceed the chirp plus twice the coarse uncertainty.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldMeshTuningLimits {
    /// Below this a round cannot finish before the next schedule is due.
    pub periodic_round_interval_minimum_ms: u64,
    pub periodic_round_interval_maximum_ms: u64,
    pub schedule_lead_time_maximum_ms: u64,
    pub slot_duration_maximum_ms: u64,
    pub coarse_schedule_uncertainty_maximum_ms: u64,
    pub air_temperature_minimum_c: f64,
    pub air_temperature_maximum_c: f64,
    pub chirp_duration_minimum_s: f64,
    pub chirp_duration_maximum_s: f64,
    /// The band must sit strictly inside (0, this) Hz.
    pub chirp_band_upper_exclusive_hz: f64,
    pub chirp_peak_maximum_dbfs: f64,
}

impl Default for FieldMeshTuningLimits {
    fn default() -> Self {
        Self {
            periodic_round_interval_minimum_ms: 2_000,
            // An hour: past this the clock filter has long lost the rate.
            periodic_round_interval_maximum_ms: 3_600_000,
            // Wi-Fi power save needs ~1 s; 30 s is far beyond any link.
            schedule_lead_time_maximum_ms: 30_000,
            // Plan: 0.20–0.25 s slots; 2 s already wastes most of a round.
            slot_duration_maximum_ms: 2_000,
            coarse_schedule_uncertainty_maximum_ms: 1_000,
            air_temperature_minimum_c: -40.0,
            air_temperature_maximum_c: 60.0,
            chirp_duration_minimum_s: MINIMUM_CHIRP_DURATION_S,
            chirp_duration_maximum_s: MAXIMUM_CHIRP_DURATION_S,
            chirp_band_upper_exclusive_hz: NYQUIST_HZ,
            chirp_peak_maximum_dbfs: MAXIMUM_PEAK_DBFS,
        }
    }
}

/// The tuning value a violation is about (names match the Kotlin
/// `FieldSettingField` entries where one exists).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldMeshTuningField {
    PeriodicRoundIntervalMs,
    ScheduleLeadTimeMs,
    SlotDurationMs,
    CoarseScheduleUncertaintyMs,
    WaveformBand,
    WaveformDuration,
    AirTemperatureC,
    ChirpPeakDbfs,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldMeshTuningViolation {
    pub field: FieldMeshTuningField,
    pub detail: String,
}

#[uniffi::export]
pub fn field_mesh_tuning_limits() -> FieldMeshTuningLimits {
    FieldMeshTuningLimits::default()
}

/// Every violation of `field_mesh_tuning_limits()`; empty = valid.
#[uniffi::export]
pub fn validate_field_mesh_tuning(tuning: FieldMeshTuning) -> Vec<FieldMeshTuningViolation> {
    mesh_tuning_violations(&tuning, &FieldMeshTuningLimits::default())
}

fn at_most(violations: &mut Vec<FieldMeshTuningViolation>, field: FieldMeshTuningField, name: &str, value_ms: u64, maximum_ms: u64) {
    if value_ms > maximum_ms {
        violations.push(FieldMeshTuningViolation { field, detail: format!("{name} {value_ms} ms above {maximum_ms} ms") });
    }
}

pub(crate) fn mesh_tuning_violations(tuning: &FieldMeshTuning, limits: &FieldMeshTuningLimits) -> Vec<FieldMeshTuningViolation> {
    use FieldMeshTuningField as Field;
    let mut violations = Vec::new();
    let mut violate = |field, detail: String| violations.push(FieldMeshTuningViolation { field, detail });
    let waveform = &tuning.waveform;
    let band_is_valid = waveform.band_low_hz.is_finite()
        && waveform.band_high_hz.is_finite()
        && waveform.band_low_hz > 0.0
        && waveform.band_high_hz > waveform.band_low_hz
        && waveform.band_high_hz < limits.chirp_band_upper_exclusive_hz;
    if !band_is_valid {
        violate(
            Field::WaveformBand,
            format!("chirp band {}..{} Hz must sit inside (0, {}) Hz", waveform.band_low_hz, waveform.band_high_hz, limits.chirp_band_upper_exclusive_hz),
        );
    }
    if !(limits.chirp_duration_minimum_s..=limits.chirp_duration_maximum_s).contains(&waveform.duration_s) {
        violate(
            Field::WaveformDuration,
            format!("chirp duration {} s outside {}..={} s", waveform.duration_s, limits.chirp_duration_minimum_s, limits.chirp_duration_maximum_s),
        );
    }
    if !(limits.air_temperature_minimum_c..=limits.air_temperature_maximum_c).contains(&tuning.air_temperature_c) {
        violate(
            Field::AirTemperatureC,
            format!("air temperature {} °C outside {}..={} °C", tuning.air_temperature_c, limits.air_temperature_minimum_c, limits.air_temperature_maximum_c),
        );
    }
    let chirp_ms = (waveform.duration_s * MILLISECONDS_PER_SECOND).ceil().max(0.0) as u64;
    let flight_floor_ms = chirp_ms.saturating_add(tuning.coarse_schedule_uncertainty_ms.saturating_mul(2));
    if tuning.slot_duration_ms <= flight_floor_ms {
        violate(
            Field::SlotDurationMs,
            format!(
                "slot {} ms leaves no flight time after a {chirp_ms} ms chirp and ±{} ms uncertainty",
                tuning.slot_duration_ms, tuning.coarse_schedule_uncertainty_ms
            ),
        );
    }
    if tuning.schedule_mode == FieldChirpScheduleMode::Periodic && tuning.periodic_round_interval_ms < limits.periodic_round_interval_minimum_ms {
        violate(Field::PeriodicRoundIntervalMs, format!("periodic interval below {} ms", limits.periodic_round_interval_minimum_ms));
    }
    if !tuning.chirp_peak_dbfs.is_finite() || tuning.chirp_peak_dbfs > limits.chirp_peak_maximum_dbfs {
        violate(Field::ChirpPeakDbfs, format!("chirp peak {} dBFS must be <= {}", tuning.chirp_peak_dbfs, limits.chirp_peak_maximum_dbfs));
    }
    at_most(&mut violations, Field::PeriodicRoundIntervalMs, "periodic interval", tuning.periodic_round_interval_ms, limits.periodic_round_interval_maximum_ms);
    at_most(&mut violations, Field::ScheduleLeadTimeMs, "schedule lead time", tuning.schedule_lead_time_ms, limits.schedule_lead_time_maximum_ms);
    at_most(&mut violations, Field::SlotDurationMs, "slot", tuning.slot_duration_ms, limits.slot_duration_maximum_ms);
    at_most(
        &mut violations,
        Field::CoarseScheduleUncertaintyMs,
        "coarse schedule uncertainty",
        tuning.coarse_schedule_uncertainty_ms,
        limits.coarse_schedule_uncertainty_maximum_ms,
    );
    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_tuning::default_field_mesh_tuning;

    #[test]
    fn defaults_are_valid() {
        assert!(validate_field_mesh_tuning(default_field_mesh_tuning()).is_empty());
    }

    #[test]
    fn every_violation_is_reported_with_its_field() {
        let mut tuning = default_field_mesh_tuning();
        tuning.air_temperature_c = 90.0;
        tuning.schedule_lead_time_ms = 31_000;
        tuning.periodic_round_interval_ms = 500;
        tuning.chirp_peak_dbfs = 1.0;
        let fields: Vec<FieldMeshTuningField> = validate_field_mesh_tuning(tuning).iter().map(|violation| violation.field).collect();
        assert_eq!(
            fields,
            vec![
                FieldMeshTuningField::AirTemperatureC,
                FieldMeshTuningField::PeriodicRoundIntervalMs,
                FieldMeshTuningField::ChirpPeakDbfs,
                FieldMeshTuningField::ScheduleLeadTimeMs
            ]
        );
    }

    #[test]
    fn slot_must_leave_flight_time() {
        let tuning = FieldMeshTuning { slot_duration_ms: 100, ..default_field_mesh_tuning() };
        let violations = validate_field_mesh_tuning(tuning);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].field, FieldMeshTuningField::SlotDurationMs);
    }
}

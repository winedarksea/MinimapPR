//! Session tuning the shell sets at start: chirp schedule, band, waveform,
//! lead time and air temperature, mapped onto the core `MeshConfig`. A
//! joiner's own chirp values are replaced by the host's (kind 36
//! `SessionSettings`, `mesh_device_session_settings`); output channel and
//! peak level stay per phone. Limits and validation: `mesh_tuning_limits`.

use minimappr_core::mesh::config::{ChirpScheduleMode, MeshConfig, RemoteRescoreConfig};
use minimappr_core::mesh::session_settings_application::speed_of_sound_for_air_temperature;
use minimappr_core::sync::chirp_waveform::ChirpWaveformKind;

use crate::chirp_waveforms::{validate_waveform_spec, FieldChirpWaveformKind, FieldChirpWaveformSpec, FieldStereoChannel};
use crate::error::FieldFfiError;
use crate::mesh_tuning_limits::{mesh_tuning_violations, FieldMeshTuningLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldChirpScheduleMode {
    SilentUntilNeeded,
    Periodic,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldMeshTuning {
    pub schedule_mode: FieldChirpScheduleMode,
    pub periodic_round_interval_ms: u64,
    /// Schedule → first slot. Wi-Fi power save needs about 1 s.
    pub schedule_lead_time_ms: u64,
    pub slot_duration_ms: u64,
    pub coarse_schedule_uncertainty_ms: u64,
    pub waveform: FieldChirpWaveformSpec,
    pub air_temperature_c: f64,
    /// Playback channel; `None` takes the per-model table.
    pub chirp_output_channel: Option<FieldStereoChannel>,
    pub chirp_peak_dbfs: f64,
}

/// The ideal-gas law shared with the core (`session_settings_application`).
pub fn speed_of_sound_mps(air_temperature_c: f64) -> f64 {
    speed_of_sound_for_air_temperature(air_temperature_c)
}

pub(crate) fn core_waveform_kind(kind: FieldChirpWaveformKind) -> ChirpWaveformKind {
    match kind {
        FieldChirpWaveformKind::UpDownHyperbolic => ChirpWaveformKind::UpDownHyperbolic,
        FieldChirpWaveformKind::HyperbolicFm => ChirpWaveformKind::HyperbolicFm,
        FieldChirpWaveformKind::LinearFm => ChirpWaveformKind::LinearFm,
    }
}

impl FieldMeshTuning {
    /// The first `validate_field_mesh_tuning` violation (and the waveform
    /// checks the playback buffer needs) as an error.
    pub fn validate(&self) -> Result<(), FieldFfiError> {
        validate_waveform_spec(&self.waveform)?;
        match mesh_tuning_violations(self, &FieldMeshTuningLimits::default()).into_iter().next() {
            Some(violation) => Err(FieldFfiError::InvalidArgument { detail: violation.detail }),
            None => Ok(()),
        }
    }

    pub fn speed_of_sound_mps(&self) -> f64 {
        speed_of_sound_mps(self.air_temperature_c)
    }

    pub fn apply_to(&self, config: &mut MeshConfig) {
        let scheduler = &mut config.scheduler;
        scheduler.mode = match self.schedule_mode {
            FieldChirpScheduleMode::SilentUntilNeeded => ChirpScheduleMode::SilentUntilNeeded,
            FieldChirpScheduleMode::Periodic => ChirpScheduleMode::Periodic,
        };
        scheduler.periodic_round_interval_ms = self.periodic_round_interval_ms;
        scheduler.schedule_lead_time_ms = self.schedule_lead_time_ms;
        scheduler.slot_duration_ms = self.slot_duration_ms;
        scheduler.coarse_schedule_uncertainty_ms = self.coarse_schedule_uncertainty_ms;
        scheduler.chirp_band_hz = [self.waveform.band_low_hz as f32, self.waveform.band_high_hz as f32];
        scheduler.chirp_waveform_kind = core_waveform_kind(self.waveform.kind);
        scheduler.chirp_duration_s = self.waveform.duration_s;
        config.island_sync.sound_speed_mps = self.speed_of_sound_mps();
        // The phone localizer has no classifier: phones rescore each source.
        config.attribution.remote_rescore = RemoteRescoreConfig::for_phone_mesh();
        // An overlapped source the rescores cannot name still shows, unidentified.
        config.entity_tracking.entity.surface_unattributed_localized_sources = true;
    }

    pub fn mesh_config(&self) -> Result<MeshConfig, FieldFfiError> {
        self.validate()?;
        let mut config = MeshConfig::default();
        self.apply_to(&mut config);
        Ok(config)
    }
}

/// Defaults for a live LAN session: periodic rounds and a Wi-Fi lead time.
#[uniffi::export]
pub fn default_field_mesh_tuning() -> FieldMeshTuning {
    let scheduler = MeshConfig::default().scheduler;
    FieldMeshTuning {
        schedule_mode: FieldChirpScheduleMode::Periodic,
        // 2026-11-27: a round every 5 s was audibly annoying with three
        // phones; the clock filter carries rate between rounds, so 10 s keeps
        // positions fresh. Launches can still override it (PERIODIC_MS).
        periodic_round_interval_ms: 10_000,
        schedule_lead_time_ms: 1_000,
        slot_duration_ms: scheduler.slot_duration_ms,
        coarse_schedule_uncertainty_ms: scheduler.coarse_schedule_uncertainty_ms,
        waveform: FieldChirpWaveformSpec {
            kind: FieldChirpWaveformKind::UpDownHyperbolic,
            band_low_hz: f64::from(scheduler.chirp_band_hz[0]),
            band_high_hz: f64::from(scheduler.chirp_band_hz[1]),
            duration_s: scheduler.chirp_duration_s,
        },
        air_temperature_c: 20.0,
        chirp_output_channel: None,
        chirp_peak_dbfs: -3.0,
    }
}

#[uniffi::export]
pub fn speed_of_sound_for_temperature(air_temperature_c: f64) -> f64 {
    speed_of_sound_mps(air_temperature_c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_speed_follows_temperature() {
        assert!((speed_of_sound_mps(20.0) - 343.2).abs() < 0.2);
        assert!((speed_of_sound_mps(0.0) - 331.3).abs() < 1e-9);
    }

    #[test]
    fn defaults_validate_and_map_to_periodic() {
        let config = default_field_mesh_tuning().mesh_config().unwrap();
        assert_eq!(config.scheduler.mode, ChirpScheduleMode::Periodic);
        assert_eq!(config.scheduler.schedule_lead_time_ms, 1_000);
        assert!((config.island_sync.sound_speed_mps - 343.2).abs() < 0.2);
        assert!(config.attribution.remote_rescore.enabled && config.entity_tracking.entity.surface_unattributed_localized_sources);
        assert!(!MeshConfig::default().entity_tracking.entity.surface_unattributed_localized_sources, "the server keeps its rule");
    }

    #[test]
    fn slot_too_short_for_the_chirp_is_rejected() {
        let tuning = FieldMeshTuning { slot_duration_ms: 100, ..default_field_mesh_tuning() };
        assert!(tuning.validate().is_err());
    }
}

//! Minor 4: kind 36 `SessionSettings`, the host-chosen settings every phone
//! in a session runs (ranging chirp, reportable sound categories and the
//! Stage-1 triggers they need, classifier chain).
//!
//! Logged: `FieldHostStateMachine::new_session` appends it before the host's
//! own member record, so it is entry 1 of every session log and reaches each
//! joiner (and any successor host) through the mirror. A later entry with a
//! higher `settings_epoch` replaces it (`mesh::session_settings_application`).

use serde::{Deserialize, Serialize};

use super::wire_codes::{ChirpScheduleModeCode, ChirpWaveformKindCode, FrequencyBandHz, ReportableSoundCategoryCode};

/// The ranging chirp and its schedule. Durations travel as whole
/// milliseconds; the host runs exactly the quantized values it publishes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionChirpSettings {
    pub waveform_kind: ChirpWaveformKindCode,
    pub band: FrequencyBandHz,
    pub duration_ms: u16,
    pub slot_duration_ms: u16,
    pub coarse_schedule_uncertainty_ms: u16,
    pub schedule_mode: ChirpScheduleModeCode,
    pub periodic_round_interval_ms: u32,
    pub schedule_lead_time_ms: u16,
    /// Sets the speed of sound every phone ranges with.
    pub air_temperature_c: f32,
}

/// One enabled classifier with the thresholds the host chose. Optional
/// gates are the embedding-head frame vote's (`None` = backend default;
/// the drone head's `min_winning_frame_count` default is the server's, 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionClassifierMember {
    pub classifier_model_id: u16,
    pub min_confidence: f32,
    pub min_frame_fraction: Option<f32>,
    pub ambient_margin: Option<f32>,
    pub min_mean_confidence: Option<f32>,
    /// Frames the winning class must win (short-clip rule).
    pub min_winning_frame_count: Option<u32>,
}

/// The host's place and BirdNET week, snapped to a coarse grid
/// (`field_classification::session_region`). Every phone evaluates the
/// geomodel here, so all phones share one "unusual here" species list.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SessionRegion {
    pub latitude_degrees: f32,
    pub longitude_degrees: f32,
    /// 1..=48: four weeks a month (BirdNET geomodel convention).
    pub birdnet_week: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSettings {
    /// 1 at session start; each later change by the host is one higher.
    pub settings_epoch: u32,
    pub chirp: SessionChirpSettings,
    /// What the session reports, chosen apart from which models run. Never
    /// empty; each phone runs the Birds and/or low-band Stage-1 trigger the
    /// set needs.
    pub reportable_sound_categories: Vec<ReportableSoundCategoryCode>,
    /// Enabled members in chain order.
    pub classifier_members: Vec<SessionClassifierMember>,
    /// None: the host has no fix yet or does not flag unusual species.
    pub region: Option<SessionRegion>,
}

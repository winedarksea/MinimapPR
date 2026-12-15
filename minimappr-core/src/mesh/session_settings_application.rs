//! Kind 36 `SessionSettings` between the wire and the running config: the
//! host builds it from its own scheduler config and publishes it (entry 1
//! of the log at `new_session`, a higher epoch for a later change); every
//! node applies the newest epoch it mirrors to its scheduler config.
//!
//! Only the scheduler fields live in `MeshConfig`. The waveform buffers,
//! detector, speed of sound and Stage-1 triggers are built by the device
//! shell (`minimappr-ffi` `mesh_device_session_settings`) from the same
//! record, so every phone ranges with the host's chirp.

use std::fmt;

use crate::protocol::mesh_messages::EventLogEntry;
use crate::protocol::session_messages::NodeDescriptor;
use crate::protocol::session_settings_messages::{SessionChirpSettings, SessionSettings};
use crate::field_classification::{distinct_categories, stage1_detection_modes_for_categories, ReportableSoundCategory};
use crate::protocol::wire_codes::{ChirpScheduleModeCode, ChirpWaveformKindCode, FrequencyBandHz, ReportableSoundCategoryCode};
use crate::protocol::{FieldMessage, NodeId};
use crate::stage1::Stage1DetectionMode;
use crate::sync::chirp_waveform::ChirpWaveformKind;

use super::config::{ChirpScheduleMode, ChirpSchedulerConfig, MeshConfig};
use super::event_log::decode_entry;
use super::host_state_machine::{FieldHostStateMachine, HostAction};
use super::host_transport_policy::{CellLinkQuality, HostTransportPolicy, SessionTransportPreference};
use super::MeshMilliseconds;

/// Dry air at 0 °C and the ideal-gas law c = c0 · sqrt(1 + T/273.15);
/// humidity adds < 0.4 % and is ignored.
pub const SOUND_SPEED_AT_ZERO_CELSIUS_MPS: f64 = 331.3;
pub const ZERO_CELSIUS_IN_KELVIN: f64 = 273.15;
const MILLISECONDS_PER_SECOND: f64 = 1_000.0;
/// The first epoch of a session (`new_session`).
pub const INITIAL_SESSION_SETTINGS_EPOCH: u32 = 1;

pub fn speed_of_sound_for_air_temperature(air_temperature_c: f64) -> f64 {
    SOUND_SPEED_AT_ZERO_CELSIUS_MPS * (1.0 + air_temperature_c / ZERO_CELSIUS_IN_KELVIN).sqrt()
}

/// Inverse of [`speed_of_sound_for_air_temperature`], for configs that carry
/// only a speed (the mesh simulator).
pub fn air_temperature_for_speed_of_sound(sound_speed_mps: f64) -> f64 {
    ZERO_CELSIUS_IN_KELVIN * ((sound_speed_mps / SOUND_SPEED_AT_ZERO_CELSIUS_MPS).powi(2) - 1.0)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSettingsError {
    /// A scheduler duration does not fit its wire field.
    DurationDoesNotFitWire { field: &'static str, value_ms: u64, maximum_ms: u64 },
    /// A code from another build; the record cannot be applied.
    UnrecognizedWireCode { field: &'static str, code: u8 },
    /// A session must report at least one category, or no trigger runs.
    NoReportableSoundCategory,
}

impl fmt::Display for SessionSettingsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DurationDoesNotFitWire { field, value_ms, maximum_ms } => {
                write!(formatter, "session setting {field} = {value_ms} ms exceeds the wire maximum {maximum_ms} ms")
            }
            Self::UnrecognizedWireCode { field, code } => write!(formatter, "session setting {field} has unknown code {code}"),
            Self::NoReportableSoundCategory => write!(formatter, "session settings name no reportable sound category"),
        }
    }
}

impl std::error::Error for SessionSettingsError {}

pub fn chirp_waveform_kind_code(kind: ChirpWaveformKind) -> ChirpWaveformKindCode {
    match kind {
        ChirpWaveformKind::UpDownHyperbolic => ChirpWaveformKindCode::UpDownHyperbolic,
        ChirpWaveformKind::HyperbolicFm => ChirpWaveformKindCode::HyperbolicFm,
        ChirpWaveformKind::LinearFm => ChirpWaveformKindCode::LinearFm,
        ChirpWaveformKind::SessionCodedUpDown => ChirpWaveformKindCode::SessionCodedUpDown,
    }
}

pub fn chirp_waveform_kind_from_code(code: ChirpWaveformKindCode) -> Result<ChirpWaveformKind, SessionSettingsError> {
    match code {
        ChirpWaveformKindCode::UpDownHyperbolic => Ok(ChirpWaveformKind::UpDownHyperbolic),
        ChirpWaveformKindCode::HyperbolicFm => Ok(ChirpWaveformKind::HyperbolicFm),
        ChirpWaveformKindCode::LinearFm => Ok(ChirpWaveformKind::LinearFm),
        ChirpWaveformKindCode::SessionCodedUpDown => Ok(ChirpWaveformKind::SessionCodedUpDown),
        ChirpWaveformKindCode::Unrecognized(code) => Err(SessionSettingsError::UnrecognizedWireCode { field: "waveform_kind", code }),
    }
}

pub fn chirp_schedule_mode_code(mode: ChirpScheduleMode) -> ChirpScheduleModeCode {
    match mode {
        ChirpScheduleMode::SilentUntilNeeded => ChirpScheduleModeCode::SilentUntilNeeded,
        ChirpScheduleMode::Periodic => ChirpScheduleModeCode::Periodic,
    }
}

pub fn chirp_schedule_mode_from_code(code: ChirpScheduleModeCode) -> Result<ChirpScheduleMode, SessionSettingsError> {
    match code {
        ChirpScheduleModeCode::SilentUntilNeeded => Ok(ChirpScheduleMode::SilentUntilNeeded),
        ChirpScheduleModeCode::Periodic => Ok(ChirpScheduleMode::Periodic),
        ChirpScheduleModeCode::Unrecognized(code) => Err(SessionSettingsError::UnrecognizedWireCode { field: "schedule_mode", code }),
    }
}

pub fn reportable_sound_category_code(category: ReportableSoundCategory) -> ReportableSoundCategoryCode {
    match category {
        ReportableSoundCategory::Birds => ReportableSoundCategoryCode::Birds,
        ReportableSoundCategory::Drone => ReportableSoundCategoryCode::Drone,
        ReportableSoundCategory::GunshotExplosion => ReportableSoundCategoryCode::GunshotExplosion,
    }
}

/// The wire set for `categories`: distinct, in the order given; refused
/// when empty.
pub fn reportable_sound_category_codes(categories: &[ReportableSoundCategory]) -> Result<Vec<ReportableSoundCategoryCode>, SessionSettingsError> {
    let distinct = distinct_categories(categories);
    if distinct.is_empty() {
        return Err(SessionSettingsError::NoReportableSoundCategory);
    }
    Ok(distinct.into_iter().map(reportable_sound_category_code).collect())
}

/// The record's categories; refused when any code is unknown or none is set.
pub fn reportable_sound_categories_from_codes(codes: &[ReportableSoundCategoryCode]) -> Result<Vec<ReportableSoundCategory>, SessionSettingsError> {
    let categories = codes
        .iter()
        .map(|code| match code {
            ReportableSoundCategoryCode::Birds => Ok(ReportableSoundCategory::Birds),
            ReportableSoundCategoryCode::Drone => Ok(ReportableSoundCategory::Drone),
            ReportableSoundCategoryCode::GunshotExplosion => Ok(ReportableSoundCategory::GunshotExplosion),
            ReportableSoundCategoryCode::Unrecognized(code) => {
                Err(SessionSettingsError::UnrecognizedWireCode { field: "reportable_sound_categories", code: *code })
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let distinct = distinct_categories(&categories);
    if distinct.is_empty() {
        return Err(SessionSettingsError::NoReportableSoundCategory);
    }
    Ok(distinct)
}

/// The Stage-1 triggers a phone runs for the record.
pub fn stage1_detection_modes_for_settings(settings: &SessionSettings) -> Result<Vec<Stage1DetectionMode>, SessionSettingsError> {
    Ok(stage1_detection_modes_for_categories(&reportable_sound_categories_from_codes(&settings.reportable_sound_categories)?))
}

fn milliseconds_on_wire<T: TryFrom<u64>>(field: &'static str, value_ms: u64, maximum_ms: u64) -> Result<T, SessionSettingsError> {
    T::try_from(value_ms).map_err(|_| SessionSettingsError::DurationDoesNotFitWire { field, value_ms, maximum_ms })
}

/// The host's scheduler as published. The chirp duration is rounded to
/// whole milliseconds (the wire unit); `apply_session_chirp_settings` then
/// gives the host the same quantized value its joiners run.
pub fn session_chirp_settings_from_scheduler(
    scheduler: &ChirpSchedulerConfig,
    air_temperature_c: f64,
) -> Result<SessionChirpSettings, SessionSettingsError> {
    let u16_maximum = u64::from(u16::MAX);
    let duration_ms = (scheduler.chirp_duration_s * MILLISECONDS_PER_SECOND).round().max(0.0) as u64;
    Ok(SessionChirpSettings {
        waveform_kind: chirp_waveform_kind_code(scheduler.chirp_waveform_kind),
        band: FrequencyBandHz { low_hz: scheduler.chirp_band_hz[0], high_hz: scheduler.chirp_band_hz[1] },
        duration_ms: milliseconds_on_wire("duration_ms", duration_ms, u16_maximum)?,
        slot_duration_ms: milliseconds_on_wire("slot_duration_ms", scheduler.slot_duration_ms, u16_maximum)?,
        coarse_schedule_uncertainty_ms: milliseconds_on_wire(
            "coarse_schedule_uncertainty_ms",
            scheduler.coarse_schedule_uncertainty_ms,
            u16_maximum,
        )?,
        schedule_mode: chirp_schedule_mode_code(scheduler.mode),
        periodic_round_interval_ms: milliseconds_on_wire(
            "periodic_round_interval_ms",
            scheduler.periodic_round_interval_ms,
            u64::from(u32::MAX),
        )?,
        schedule_lead_time_ms: milliseconds_on_wire("schedule_lead_time_ms", scheduler.schedule_lead_time_ms, u16_maximum)?,
        air_temperature_c: air_temperature_c as f32,
    })
}

/// Overwrites the scheduler fields the record carries; nothing changes when
/// a code is unrecognized.
pub fn apply_session_chirp_settings(scheduler: &mut ChirpSchedulerConfig, chirp: &SessionChirpSettings) -> Result<(), SessionSettingsError> {
    let waveform_kind = chirp_waveform_kind_from_code(chirp.waveform_kind)?;
    let mode = chirp_schedule_mode_from_code(chirp.schedule_mode)?;
    scheduler.chirp_waveform_kind = waveform_kind;
    scheduler.mode = mode;
    scheduler.chirp_band_hz = [chirp.band.low_hz, chirp.band.high_hz];
    scheduler.chirp_duration_s = f64::from(chirp.duration_ms) / MILLISECONDS_PER_SECOND;
    scheduler.slot_duration_ms = u64::from(chirp.slot_duration_ms);
    scheduler.coarse_schedule_uncertainty_ms = u64::from(chirp.coarse_schedule_uncertainty_ms);
    scheduler.periodic_round_interval_ms = u64::from(chirp.periodic_round_interval_ms);
    scheduler.schedule_lead_time_ms = u64::from(chirp.schedule_lead_time_ms);
    Ok(())
}

/// Whether `candidate` should replace what a node has applied.
pub fn supersedes(candidate: &SessionSettings, current: Option<&SessionSettings>) -> bool {
    current.is_none_or(|current| candidate.settings_epoch > current.settings_epoch)
}

/// The newest-epoch record in a log (a successor host restoring).
pub fn latest_session_settings_in_log(entries: &[EventLogEntry]) -> Option<SessionSettings> {
    entries.iter().filter_map(decode_entry).fold(None, |latest, record| match record {
        FieldMessage::SessionSettings(settings) if supersedes(&settings, latest.as_ref()) => Some(settings),
        _ => latest,
    })
}

/// Session members' models this phone cannot run, in chain order. Such a
/// phone stays on duty with the models it has.
pub fn missing_classifier_model_ids(settings: &SessionSettings, available_classifier_model_ids: &[u16]) -> Vec<u16> {
    let mut missing = Vec::new();
    for member in &settings.classifier_members {
        let id = member.classifier_model_id;
        if !available_classifier_model_ids.contains(&id) && !missing.contains(&id) {
            missing.push(id);
        }
    }
    missing
}

/// Everything `new_session` needs about the host itself and the settings it
/// starts the session with (`settings_epoch` is set to 1).
#[derive(Debug, Clone)]
pub struct HostSessionOpening {
    pub host_node_id: NodeId,
    pub host_descriptor: NodeDescriptor,
    pub host_display_name: Option<String>,
    pub host_available_classifier_model_ids: Vec<u16>,
    pub session_settings: SessionSettings,
}

impl Default for SessionChirpSettings {
    /// The default `MeshConfig` scheduler, ranged at its speed of sound.
    fn default() -> Self {
        let config = MeshConfig::default();
        let air_temperature_c = air_temperature_for_speed_of_sound(config.island_sync.sound_speed_mps);
        session_chirp_settings_from_scheduler(&config.scheduler, air_temperature_c)
            .expect("the default chirp scheduler fits the wire")
    }
}

impl Default for SessionSettings {
    /// What [`HostSessionOpening::for_mesh_config`] publishes for the default
    /// `MeshConfig`: epoch 1, Birds only, no classifier members, no region.
    fn default() -> Self {
        Self {
            settings_epoch: INITIAL_SESSION_SETTINGS_EPOCH,
            chirp: SessionChirpSettings::default(),
            reportable_sound_categories: vec![ReportableSoundCategoryCode::Birds],
            classifier_members: Vec::new(),
            region: None,
        }
    }
}

impl HostSessionOpening {
    /// Settings straight from `config`'s scheduler (temperature from its
    /// speed of sound), Birds only, no classifier members and no name:
    /// for the simulator and tests, which configure through `MeshConfig`.
    pub fn for_mesh_config(host_node_id: NodeId, host_descriptor: NodeDescriptor, config: &MeshConfig) -> Result<Self, SessionSettingsError> {
        let air_temperature_c = air_temperature_for_speed_of_sound(config.island_sync.sound_speed_mps);
        Ok(Self {
            host_node_id,
            host_descriptor,
            host_display_name: None,
            host_available_classifier_model_ids: Vec::new(),
            session_settings: SessionSettings {
                settings_epoch: INITIAL_SESSION_SETTINGS_EPOCH,
                chirp: session_chirp_settings_from_scheduler(&config.scheduler, air_temperature_c)?,
                reportable_sound_categories: vec![ReportableSoundCategoryCode::Birds],
                classifier_members: Vec::new(),
                region: None,
            },
        })
    }
}

impl FieldHostStateMachine {
    /// Start a session on this device: the session settings are entry 1 of
    /// the log, then the host's member record.
    pub fn new_session(
        opening: HostSessionOpening,
        config: MeshConfig,
        preference: SessionTransportPreference,
        cell: CellLinkQuality,
        now_ms: MeshMilliseconds,
    ) -> Result<(Self, Vec<HostAction>), SessionSettingsError> {
        let HostSessionOpening { host_node_id, host_descriptor, host_display_name, host_available_classifier_model_ids, session_settings } = opening;
        let (transport, decision) = HostTransportPolicy::new(preference, cell);
        let mut host = Self::with_parts(host_node_id, 1, config, transport);
        host.publish_session_settings(session_settings)?;
        let self_path = host.self_path_length_for(&host_descriptor);
        if let Some(record) = host.membership.admit(host_node_id, host_descriptor, host_display_name, host_available_classifier_model_ids, self_path) {
            host.append(&FieldMessage::SessionMemberRecord(record));
        }
        host.membership.note_heard(host_node_id, now_ms);
        let mut actions = vec![HostAction::SwitchTransport(decision)];
        actions.extend(host.announce_transport(decision, now_ms));
        Ok((host, actions))
    }

    /// Logs `settings` under the next epoch and runs its schedule from now
    /// on. Joiners apply it from their mirror; a phone device drops rounds
    /// it had planned under the previous chirp (`adopt_session_settings`).
    pub fn publish_session_settings(&mut self, mut settings: SessionSettings) -> Result<SessionSettings, SessionSettingsError> {
        settings.settings_epoch = self
            .session_settings
            .as_ref()
            .map_or(INITIAL_SESSION_SETTINGS_EPOCH, |current| current.settings_epoch + 1);
        apply_session_chirp_settings(&mut self.config.scheduler, &settings.chirp)?;
        self.append(&FieldMessage::SessionSettings(settings.clone()));
        self.session_settings = Some(settings.clone());
        Ok(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings_for(scheduler: &ChirpSchedulerConfig) -> SessionSettings {
        SessionSettings {
            settings_epoch: INITIAL_SESSION_SETTINGS_EPOCH,
            chirp: session_chirp_settings_from_scheduler(scheduler, 20.0).unwrap(),
            reportable_sound_categories: vec![ReportableSoundCategoryCode::Birds],
            classifier_members: Vec::new(),
            region: None,
        }
    }

    #[test]
    fn default_session_settings_match_the_default_mesh_opening() {
        let opening = HostSessionOpening::for_mesh_config(
            NodeId(1),
            super::super::host_membership::tests::test_phone_descriptor(),
            &MeshConfig::default(),
        )
        .unwrap();
        assert_eq!(SessionSettings::default(), opening.session_settings);
    }

    #[test]
    fn default_scheduler_round_trips_exactly_through_the_wire_record() {
        let original = MeshConfig::default().scheduler;
        let mut applied = ChirpSchedulerConfig { slot_duration_ms: 1, chirp_duration_s: 0.2, ..original.clone() };
        apply_session_chirp_settings(&mut applied, &settings_for(&original).chirp).unwrap();
        assert_eq!(applied, original);
    }

    #[test]
    fn oversized_durations_are_refused_not_truncated() {
        let scheduler = ChirpSchedulerConfig { schedule_lead_time_ms: 70_000, ..MeshConfig::default().scheduler };
        let error = session_chirp_settings_from_scheduler(&scheduler, 20.0).unwrap_err();
        assert!(matches!(error, SessionSettingsError::DurationDoesNotFitWire { field: "schedule_lead_time_ms", .. }));
    }

    #[test]
    fn unrecognized_codes_leave_the_scheduler_untouched() {
        let original = MeshConfig::default().scheduler;
        let mut chirp = settings_for(&original).chirp;
        chirp.slot_duration_ms = 999;
        chirp.schedule_mode = ChirpScheduleModeCode::Unrecognized(9);
        let mut scheduler = original.clone();
        assert!(apply_session_chirp_settings(&mut scheduler, &chirp).is_err());
        assert_eq!(scheduler, original);
    }

    #[test]
    fn categories_round_trip_distinct_and_never_empty() {
        let codes = reportable_sound_category_codes(&[ReportableSoundCategory::Drone, ReportableSoundCategory::Birds, ReportableSoundCategory::Drone]).unwrap();
        assert_eq!(codes, vec![ReportableSoundCategoryCode::Drone, ReportableSoundCategoryCode::Birds]);
        assert_eq!(
            reportable_sound_categories_from_codes(&codes).unwrap(),
            vec![ReportableSoundCategory::Drone, ReportableSoundCategory::Birds]
        );
        assert_eq!(reportable_sound_category_codes(&[]), Err(SessionSettingsError::NoReportableSoundCategory));
        assert_eq!(reportable_sound_categories_from_codes(&[]), Err(SessionSettingsError::NoReportableSoundCategory));
        assert!(matches!(
            reportable_sound_categories_from_codes(&[ReportableSoundCategoryCode::Unrecognized(9)]),
            Err(SessionSettingsError::UnrecognizedWireCode { field: "reportable_sound_categories", code: 9 })
        ));
    }

    #[test]
    fn temperature_law_inverts() {
        let speed = speed_of_sound_for_air_temperature(20.0);
        assert!((speed - 343.2).abs() < 0.2);
        assert!((air_temperature_for_speed_of_sound(speed) - 20.0).abs() < 1e-9);
    }

    #[test]
    fn missing_models_are_listed_once_in_chain_order() {
        let mut settings = settings_for(&MeshConfig::default().scheduler);
        let member = |classifier_model_id| crate::protocol::session_settings_messages::SessionClassifierMember {
            classifier_model_id,
            min_confidence: 0.5,
            min_frame_fraction: None,
            ambient_margin: None,
            min_mean_confidence: None,
            min_winning_frame_count: None,
        };
        settings.classifier_members = vec![member(4), member(3), member(5), member(4)];
        assert_eq!(missing_classifier_model_ids(&settings, &[3]), vec![4, 5]);
        assert!(missing_classifier_model_ids(&settings, &[3, 4, 5]).is_empty());
    }
}

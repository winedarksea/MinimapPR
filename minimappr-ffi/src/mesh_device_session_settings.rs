//! Kind 36 `SessionSettings` on a device (FFI v6, protocol minor 4).
//!
//! - Host: `FieldMeshDevice::new` builds the record from its tuning, its
//!   reportable sound categories and `session_classifier_members`, runs
//!   exactly what it publishes (chirp duration quantized to whole ms) and
//!   logs it as entry 1. `update_session_settings` publishes a later epoch.
//! - Joiner: its node mirrors the record; before the next node actions are
//!   carried out the device rebuilds its chirp runtime from the host's chirp
//!   (keeping its own output channel and peak level) and runs the Stage-1
//!   triggers the host's categories need, then notices
//!   `SessionSettingsApplied` and, when a session model is not installed
//!   here, `SessionModelMissing`. Until the first record is adopted the
//!   joiner skips chirp rounds, so it never ranges with its own chirp. A
//!   phone missing a model stays on duty with the models it has
//!   (`locally_missing_classifier_model_ids` says which).
//! - Region: the host's coarse place and week (`publish_session_region`,
//!   `mesh_device_session_region`) ride the same record; a region-only epoch
//!   leaves the chirp runtime alone and raises no notice.

use minimappr_core::classifier_chain::FieldPhoneClassifierBackend;
use minimappr_core::mesh::session_settings_application::{
    chirp_schedule_mode_from_code, chirp_waveform_kind_from_code, missing_classifier_model_ids, reportable_sound_categories_from_codes,
    reportable_sound_category_codes, session_chirp_settings_from_scheduler, stage1_detection_modes_for_settings, INITIAL_SESSION_SETTINGS_EPOCH,
};
use minimappr_core::field_classification::{classifier_model_ids_for_categories, stage1_detection_modes_for_categories};
use minimappr_core::mesh::config::ChirpScheduleMode;
use minimappr_core::protocol::session_settings_messages::{SessionChirpSettings, SessionClassifierMember, SessionSettings};
use minimappr_core::stage1::Stage1DetectionMode;
use minimappr_core::sync::chirp_waveform::ChirpWaveformKind;

use crate::chirp_waveforms::{FieldChirpWaveformKind, FieldChirpWaveformSpec};
use crate::error::FieldFfiError;
use crate::mesh_device::{DeviceState, FieldDeviceAction, FieldDeviceNotice, FieldMeshDevice};
use crate::mesh_device_chirp_runtime::ChirpRuntime;
use crate::mesh_device_session_region::FieldSessionRegion;
use crate::mesh_tuning::{FieldChirpScheduleMode, FieldMeshTuning};
use crate::reportable_sound_category_ffi::{core_categories, FieldReportableSoundCategory};
use crate::stage1_detector::FieldStage1Mode;
use crate::sync_status::FieldDeviceRole;

const MILLISECONDS_PER_SECOND: f64 = 1_000.0;

/// One enabled classifier and its thresholds (wire `SessionClassifierMember`).
/// `classifier_model_id`: 3 BirdNET, 4 YAMNet, 5 drone head.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldSessionClassifierMember {
    pub classifier_model_id: u16,
    pub min_confidence: f32,
    pub min_frame_fraction: Option<f32>,
    pub ambient_margin: Option<f32>,
    pub min_mean_confidence: Option<f32>,
    /// Embedding heads: frames the winning class must win (None: the
    /// phone default, the server's 2).
    #[uniffi(default = None)]
    pub min_winning_frame_count: Option<u32>,
}

/// The settings this phone runs, as the host published them.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldSessionSettings {
    pub settings_epoch: u32,
    pub schedule_mode: FieldChirpScheduleMode,
    pub periodic_round_interval_ms: u64,
    pub schedule_lead_time_ms: u64,
    pub slot_duration_ms: u64,
    pub coarse_schedule_uncertainty_ms: u64,
    pub waveform: FieldChirpWaveformSpec,
    pub air_temperature_c: f64,
    /// What the session reports, as the host chose it.
    pub reportable_sound_categories: Vec<FieldReportableSoundCategory>,
    /// The Stage-1 triggers the categories run here, Birds first.
    pub stage1_modes: Vec<FieldStage1Mode>,
    /// Enabled members in chain order.
    pub classifier_members: Vec<FieldSessionClassifierMember>,
    /// Session models this phone did not list in
    /// `FieldDeviceSetup.available_classifier_model_ids`.
    pub locally_missing_classifier_model_ids: Vec<u16>,
    /// The host's coarse region (None: no fix yet, or unusual-species
    /// flagging is off on the host). Every phone evaluates the geomodel here.
    #[uniffi(default = None)]
    pub session_region: Option<FieldSessionRegion>,
}

/// What the device keeps about the session's settings.
pub(crate) struct DeviceSessionSettings {
    /// This phone's own tuning: channel and peak level always come from it.
    pub local_tuning: FieldMeshTuning,
    pub available_classifier_model_ids: Vec<u16>,
    pub adopted: Option<SessionSettings>,
    /// Epoch whose record this build could not run (not retried).
    pub refused_epoch: Option<u32>,
    pub rounds_skipped_before_settings: u64,
}

impl DeviceSessionSettings {
    pub fn new(local_tuning: FieldMeshTuning, available_classifier_model_ids: Vec<u16>) -> Self {
        Self { local_tuning, available_classifier_model_ids, adopted: None, refused_epoch: None, rounds_skipped_before_settings: 0 }
    }

    pub fn ranging_allowed(&self) -> bool {
        self.adopted.is_some()
    }
}

fn unit_interval(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

pub(crate) fn validate_session_classifier_members(members: &[FieldSessionClassifierMember]) -> Result<(), FieldFfiError> {
    for member in members {
        FieldPhoneClassifierBackend::from_classifier_model_id(member.classifier_model_id)
            .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        let gates = [Some(member.min_confidence), member.min_frame_fraction, member.ambient_margin, member.min_mean_confidence];
        if !gates.into_iter().flatten().all(unit_interval) {
            return Err(FieldFfiError::InvalidArgument {
                detail: format!("classifier model {} thresholds must lie in [0, 1]", member.classifier_model_id),
            });
        }
        if member.min_winning_frame_count == Some(0) {
            return Err(FieldFfiError::InvalidArgument {
                detail: format!("classifier model {} min_winning_frame_count must be at least 1", member.classifier_model_id),
            });
        }
    }
    Ok(())
}

fn wire_member(member: &FieldSessionClassifierMember) -> SessionClassifierMember {
    SessionClassifierMember {
        classifier_model_id: member.classifier_model_id,
        min_confidence: member.min_confidence,
        min_frame_fraction: member.min_frame_fraction,
        ambient_margin: member.ambient_margin,
        min_mean_confidence: member.min_mean_confidence,
        min_winning_frame_count: member.min_winning_frame_count,
    }
}

fn ffi_member(member: &SessionClassifierMember) -> FieldSessionClassifierMember {
    FieldSessionClassifierMember {
        classifier_model_id: member.classifier_model_id,
        min_confidence: member.min_confidence,
        min_frame_fraction: member.min_frame_fraction,
        ambient_margin: member.ambient_margin,
        min_mean_confidence: member.min_mean_confidence,
        min_winning_frame_count: member.min_winning_frame_count,
    }
}

/// The Stage-1 triggers `categories` need; refused when none is selected
/// (no trigger would ever open a window).
pub(crate) fn stage1_detection_modes_for_field_categories(
    categories: &[FieldReportableSoundCategory],
) -> Result<Vec<Stage1DetectionMode>, FieldFfiError> {
    let modes = stage1_detection_modes_for_categories(&core_categories(categories));
    if modes.is_empty() {
        return Err(FieldFfiError::InvalidArgument { detail: "select at least one reportable sound category".into() });
    }
    Ok(modes)
}

/// Every model a selected category needs must be a session member: a
/// Drone session with BirdNET alone would open low-band windows that no
/// model can name. Refused rather than adding members behind the shell's
/// back; the shell picks members with `classifier_model_ids_for_sound_categories`.
fn validate_members_serve_categories(categories: &[FieldReportableSoundCategory], members: &[FieldSessionClassifierMember]) -> Result<(), FieldFfiError> {
    let missing: Vec<u16> = classifier_model_ids_for_categories(&core_categories(categories))
        .into_iter()
        .filter(|model_id| !members.iter().any(|member| member.classifier_model_id == *model_id))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(FieldFfiError::InvalidArgument {
        detail: format!("the selected sound categories need classifier models {missing:?}, which are not session members"),
    })
}

/// The record a host publishes for `tuning` (validated first).
pub(crate) fn session_settings_for_host(
    tuning: &FieldMeshTuning,
    categories: &[FieldReportableSoundCategory],
    members: &[FieldSessionClassifierMember],
) -> Result<SessionSettings, FieldFfiError> {
    validate_session_classifier_members(members)?;
    validate_members_serve_categories(categories, members)?;
    let reportable_sound_categories = reportable_sound_category_codes(&core_categories(categories)).map_err(settings_error)?;
    let config = tuning.mesh_config()?;
    let chirp = session_chirp_settings_from_scheduler(&config.scheduler, tuning.air_temperature_c)
        .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
    Ok(SessionSettings {
        settings_epoch: INITIAL_SESSION_SETTINGS_EPOCH,
        chirp,
        reportable_sound_categories,
        classifier_members: members.iter().map(wire_member).collect(),
        region: None,
    })
}

fn field_waveform_kind(kind: ChirpWaveformKind) -> Result<FieldChirpWaveformKind, FieldFfiError> {
    match kind {
        ChirpWaveformKind::UpDownHyperbolic => Ok(FieldChirpWaveformKind::UpDownHyperbolic),
        ChirpWaveformKind::HyperbolicFm => Ok(FieldChirpWaveformKind::HyperbolicFm),
        ChirpWaveformKind::LinearFm => Ok(FieldChirpWaveformKind::LinearFm),
        ChirpWaveformKind::SessionCodedUpDown => {
            Err(FieldFfiError::InvalidArgument { detail: "session-coded chirps are simulator-only; phones cannot play them".into() })
        }
    }
}

fn settings_error(error: impl std::fmt::Display) -> FieldFfiError {
    FieldFfiError::InvalidArgument { detail: error.to_string() }
}

/// `local` with every chirp value replaced by the session's.
pub(crate) fn tuning_with_session_chirp(local: &FieldMeshTuning, chirp: &SessionChirpSettings) -> Result<FieldMeshTuning, FieldFfiError> {
    let schedule_mode = match chirp_schedule_mode_from_code(chirp.schedule_mode).map_err(settings_error)? {
        ChirpScheduleMode::SilentUntilNeeded => FieldChirpScheduleMode::SilentUntilNeeded,
        ChirpScheduleMode::Periodic => FieldChirpScheduleMode::Periodic,
    };
    Ok(FieldMeshTuning {
        schedule_mode,
        periodic_round_interval_ms: u64::from(chirp.periodic_round_interval_ms),
        schedule_lead_time_ms: u64::from(chirp.schedule_lead_time_ms),
        slot_duration_ms: u64::from(chirp.slot_duration_ms),
        coarse_schedule_uncertainty_ms: u64::from(chirp.coarse_schedule_uncertainty_ms),
        waveform: FieldChirpWaveformSpec {
            kind: field_waveform_kind(chirp_waveform_kind_from_code(chirp.waveform_kind).map_err(settings_error)?)?,
            band_low_hz: f64::from(chirp.band.low_hz),
            band_high_hz: f64::from(chirp.band.high_hz),
            duration_s: f64::from(chirp.duration_ms) / MILLISECONDS_PER_SECOND,
        },
        air_temperature_c: f64::from(chirp.air_temperature_c),
        ..local.clone()
    })
}

fn field_session_settings(settings: &SessionSettings, tuning: &FieldMeshTuning, available: &[u16]) -> Result<FieldSessionSettings, FieldFfiError> {
    Ok(FieldSessionSettings {
        settings_epoch: settings.settings_epoch,
        schedule_mode: tuning.schedule_mode,
        periodic_round_interval_ms: tuning.periodic_round_interval_ms,
        schedule_lead_time_ms: tuning.schedule_lead_time_ms,
        slot_duration_ms: tuning.slot_duration_ms,
        coarse_schedule_uncertainty_ms: tuning.coarse_schedule_uncertainty_ms,
        waveform: tuning.waveform,
        air_temperature_c: tuning.air_temperature_c,
        reportable_sound_categories: reportable_sound_categories_from_codes(&settings.reportable_sound_categories)
            .map_err(settings_error)?
            .into_iter()
            .map(FieldReportableSoundCategory::from)
            .collect(),
        stage1_modes: stage1_detection_modes_for_settings(settings).map_err(settings_error)?.into_iter().map(FieldStage1Mode::from).collect(),
        classifier_members: settings.classifier_members.iter().map(ffi_member).collect(),
        locally_missing_classifier_model_ids: missing_classifier_model_ids(settings, available),
        session_region: settings.region.as_ref().map(FieldSessionRegion::from),
    })
}

impl DeviceState {
    /// Rebuilds the chirp runtime and Stage-1 triggers from `settings`.
    /// Nothing changes when the record cannot run on this build.
    pub(crate) fn adopt_session_settings(&mut self, settings: &SessionSettings) -> Result<(), FieldFfiError> {
        let tuning = tuning_with_session_chirp(&self.session_settings.local_tuning, &settings.chirp)?;
        let stage1_detection_modes = stage1_detection_modes_for_settings(settings).map_err(settings_error)?;
        let runtime = ChirpRuntime::build(&tuning, &self.descriptor.platform_name)?;
        if self.session_settings.adopted.is_some() {
            // Rounds planned under the previous chirp would search for the
            // wrong waveform.
            self.listener.pending.clear();
        }
        if let Some(node) = self.node.as_mut() {
            node.config = runtime.config.clone();
        }
        if let Some(host) = self.host.as_mut() {
            host.config = runtime.config.clone();
        }
        self.config = runtime.config;
        self.chirp_playback_pcm = runtime.chirp_playback_pcm;
        self.detector = runtime.detector;
        self.geometry = runtime.geometry;
        self.solve_worker.replace_localizer(Box::new(runtime.localizer));
        if stage1_detection_modes != self.buffer.stage1_detection_modes() {
            self.buffer.set_stage1_detection_modes(&stage1_detection_modes);
        }
        self.session_settings.adopted = Some(settings.clone());
        Ok(())
    }

    /// Joiner: adopt the node's mirrored record before acting on node output.
    /// Any epoch change counts, not only a newer one: the core node rolls its
    /// record back when a new host's shorter log discards the tail it came
    /// from, and the device must follow or its detector and the node's
    /// scheduler would run different chirps.
    pub(crate) fn adopt_mirrored_session_settings(&mut self, actions: &mut Vec<FieldDeviceAction>) {
        let Some(mirrored) = self.node.as_ref().and_then(|node| node.session_settings.clone()) else { return };
        let state = &self.session_settings;
        let adopted_epoch = state.adopted.as_ref().map(|settings| settings.settings_epoch);
        if adopted_epoch == Some(mirrored.settings_epoch) || state.refused_epoch == Some(mirrored.settings_epoch) {
            return;
        }
        let region_only_change = state.adopted.as_ref().is_some_and(|adopted| differs_only_in_region(adopted, &mirrored));
        if region_only_change {
            // Nothing the user chose changed: the chirp runtime (and its
            // planned rounds) stays, and the regional list follows silently.
            self.session_settings.adopted = Some(mirrored);
            return;
        }
        if self.adopt_session_settings(&mirrored).is_err() {
            self.session_settings.refused_epoch = Some(mirrored.settings_epoch);
            // The core node already put the refused record's schedule into
            // its scheduler; put back the one this device's detector and
            // listener geometry were built for, so they stay in step.
            let running_scheduler = self.config.scheduler.clone();
            if let Some(node) = self.node.as_mut() {
                node.config.scheduler = running_scheduler;
            }
            return;
        }
        actions.push(FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionSettingsApplied });
        if !missing_classifier_model_ids(&mirrored, &self.session_settings.available_classifier_model_ids).is_empty() {
            actions.push(FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionModelMissing });
        }
    }

    pub(crate) fn field_session_settings(&self) -> Option<FieldSessionSettings> {
        let settings = self.session_settings.adopted.as_ref()?;
        let tuning = tuning_with_session_chirp(&self.session_settings.local_tuning, &settings.chirp).ok()?;
        field_session_settings(settings, &tuning, &self.session_settings.available_classifier_model_ids).ok()
    }
}

#[uniffi::export]
impl FieldMeshDevice {
    /// The session settings this phone runs: the host's own from
    /// construction; a joiner's once adopted from the log (`None` before).
    pub fn session_settings(&self) -> Option<FieldSessionSettings> {
        self.lock().field_session_settings()
    }

    /// Chirp rounds a joiner skipped because no session settings were
    /// adopted yet (diagnostics).
    pub fn rounds_skipped_before_session_settings(&self) -> u64 {
        self.lock().session_settings.rounds_skipped_before_settings
    }

    /// Host only: publish new settings under the next epoch. The host runs
    /// them at once; joiners adopt them from the log within a heartbeat.
    /// Listening rounds planned under the previous chirp are dropped, not
    /// ranged with the old waveform.
    pub fn update_session_settings(
        &self,
        tuning: FieldMeshTuning,
        reportable_sound_categories: Vec<FieldReportableSoundCategory>,
        session_classifier_members: Vec<FieldSessionClassifierMember>,
    ) -> Result<FieldSessionSettings, FieldFfiError> {
        let mut state = self.lock();
        if state.role != FieldDeviceRole::Host || state.host.is_none() {
            return Err(FieldFfiError::InvalidArgument { detail: "only the hosting phone publishes session settings".into() });
        }
        let mut settings = session_settings_for_host(&tuning, &reportable_sound_categories, &session_classifier_members)?;
        // A settings edit is not a move: the published region stays.
        settings.region = state.session_settings.adopted.as_ref().and_then(|adopted| adopted.region);
        // Check it runs here before anything is logged.
        tuning_with_session_chirp(&tuning, &settings.chirp).and_then(|quantized| ChirpRuntime::build(&quantized, &state.descriptor.platform_name))?;
        let host = state.host.as_mut().expect("checked above");
        let published = host.publish_session_settings(settings).map_err(settings_error)?;
        state.session_settings.local_tuning = tuning;
        state.adopt_session_settings(&published)?;
        state.field_session_settings().ok_or_else(|| FieldFfiError::InvalidArgument { detail: "published settings unreadable".into() })
    }
}

fn differs_only_in_region(adopted: &SessionSettings, next: &SessionSettings) -> bool {
    adopted.chirp == next.chirp
        && adopted.reportable_sound_categories == next.reportable_sound_categories
        && adopted.classifier_members == next.classifier_members
        && adopted.region != next.region
}

#[cfg(test)]
mod tests {
    use minimappr_core::protocol::wire_codes::ChirpWaveformKindCode;

    use super::*;
    use crate::mesh_device::FieldDeviceSetup;
    use crate::mesh_tuning::default_field_mesh_tuning;

    const HOST_NODE_ID: u32 = 7;
    const SECOND_NS: i64 = 1_000_000_000;

    fn host_device() -> FieldMeshDevice {
        let setup = FieldDeviceSetup {
            node_id: HOST_NODE_ID,
            session_id: vec![0x5A; 16],
            role: FieldDeviceRole::Host,
            platform_name: "synthetic".into(),
            app_version: "test".into(),
            can_classify: false,
            can_emit_chirps: true,
            reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
            rolling_buffer_seconds: 20,
            display_name: None,
            transport: None,
            available_classifier_model_ids: vec![3],
        };
        FieldMeshDevice::new(setup, default_field_mesh_tuning(), SECOND_NS, None).expect("host device")
    }

    #[test]
    fn a_refused_record_leaves_the_node_on_the_schedule_the_device_runs() {
        let device = host_device();
        let running_scheduler = device.lock().config.scheduler.clone();
        {
            let mut state = device.lock();
            let host = state.host.as_mut().expect("host");
            let mut refused = host.session_settings.clone().expect("epoch 1");
            // Core-valid but unplayable on a phone, with a different slot.
            refused.chirp.waveform_kind = ChirpWaveformKindCode::SessionCodedUpDown;
            refused.chirp.slot_duration_ms += 50;
            host.publish_session_settings(refused).expect("core accepts the record");
        }
        for step in 1..=5 {
            device.tick(SECOND_NS + step * SECOND_NS);
        }
        let state = device.lock();
        let node = state.node.as_ref().expect("host node");
        assert_eq!(node.session_settings.as_ref().map(|settings| settings.settings_epoch), Some(2), "the node mirrored epoch 2");
        assert_eq!(state.session_settings.refused_epoch, Some(2));
        assert_eq!(state.session_settings.adopted.as_ref().map(|settings| settings.settings_epoch), Some(1));
        assert_eq!(node.config.scheduler, running_scheduler);
    }
}

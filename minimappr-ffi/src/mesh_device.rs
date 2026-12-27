//! One phone in a session (LAN, or the cloud relay tunnelling the same
//! envelopes; `FieldDeviceSetup.transport`): its node, its host role when it started the
//! session, the session clock, the capture anchor, the rolling buffer and
//! the chirp-round listener. Every call takes the phone's **local**
//! monotonic nanoseconds; the device converts to the host's session clock
//! for the state machines (`SessionClockAlignment`) and back to local time
//! for chirp emissions.
//!
//! Joiner lifecycle: link up → Hello (with the expected session id, or zeros
//! to adopt the host's) → host Hello names the host → clock probes until the
//! session clock locks → node state machine created and joins. The joiner
//! never hosts in this pass (`can_host = false`), so a 6 s host silence
//! cannot make it take over.
//!
//! LAN control (Hello, probes): `mesh_device_lan`. Action routing and the
//! host ↔ own-node loopback: `mesh_device_routing`.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use minimappr_core::mesh::config::MeshConfig;
use minimappr_core::mesh::host_state_machine::{FieldHostStateMachine, HostInput};
use minimappr_core::mesh::node_state_machine::{DeviceStatusChange, FieldNodeStateMachine, NodeInput};
use minimappr_core::mesh::session_clock_alignment::{SessionClockAlignment, SessionClockAlignmentConfig};
use minimappr_core::mesh::session_settings_application::HostSessionOpening;
use minimappr_core::protocol::session_messages::{DeviceAttitude, GnssFix, NodeDescriptor};
use minimappr_core::protocol::wire_codes::NodeKind;
use minimappr_core::protocol::{NodeId, SessionId};

use crate::capture_clock_anchor::CaptureClockAnchor;
use crate::chirp_detector::FieldChirpDetector;
use crate::chirp_round_listener::{run_searches, ChirpRoundListener, EmissionOutcome, ListenerClocks, ListenerGeometry, PlannedRound};
use crate::classifier_chain_ffi::default_session_classifier_members;
use crate::mesh_device_chirp_runtime::ChirpRuntime;
use crate::mesh_device_solve_worker::CallSolveWorker;
use crate::mesh_device_session_settings::{
    session_settings_for_host, stage1_detection_modes_for_field_categories, tuning_with_session_chirp, DeviceSessionSettings, FieldSessionClassifierMember,
};
use crate::error::FieldFfiError;
use crate::lan_envelope::{LanEnvelope, LanPayload, SESSION_ID_LENGTH_BYTES};
use crate::mesh_tuning::FieldMeshTuning;
pub use crate::mesh_device_setup::{FieldDeviceNotice, FieldDeviceSetup, FieldSessionTransport};
use crate::node_rolling_audio_buffer::NodeRollingAudioBuffer;
use crate::pcm16_bytes::pcm16_samples_from_little_endian_bytes;
use crate::stage1_detector::FieldStage1Event;
use crate::sync_status::{FieldDeviceRole, FieldLocalRoundStatus, PeerStatusBoard};

const PHONE_CAPTURE_SAMPLE_RATE_HZ: u32 = 48_000;
const PHONE_MICROPHONE_COUNT: u8 = 1;
/// See `mesh_node` history: caps a bad setup value before Rust allocates.
const MAXIMUM_ROLLING_BUFFER_SECONDS: u32 = 120;
const NANOSECONDS_PER_MILLISECOND: i64 = 1_000_000;

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FieldDeviceAction {
    /// `recipient_node_id` `None` = every connected phone.
    SendEnvelope { recipient_node_id: Option<u32>, envelope: Vec<u8>, is_bulk_traffic: bool },
    /// Play `pcm16_stereo_little_endian` so its first frame leaves the
    /// speaker at `emit_at_local_ns`, then call `report_chirp_emission_outcome`.
    EmitChirp { emission_id: u64, round_id: u32, emit_at_local_ns: i64, pcm16_stereo_little_endian: Vec<u8> },
    UserNotice { notice: FieldDeviceNotice },
    HostRoleChanged { is_host: bool },
    /// Score this window as heard and masked (`mesh_device_rescore`).
    RescoreSourceWindow { request_id: u32, classifier_model_id: u16, first_device_sample_index: u64, sample_count: u32, masked_spans: Vec<crate::mesh_device_rescore::FieldDeviceSampleSpan> },
}

#[derive(Debug, Default, Clone)]
pub(crate) struct DeviceCounters {
    pub emissions_requested: u64,
    pub emissions_played: u64,
    pub emissions_skipped: u64,
    pub rounds_heard: u64,
    pub encode_failures: u64,
    pub loopback_overflows: u64,
    pub rejected_hellos: u64,
    pub dropped_unadmitted_frames: u64,
    /// Field frames dropped because the sender runs another protocol minor.
    pub refused_other_protocol_minor_frames: u64,
}

pub(crate) struct DeviceState {
    pub node_id: NodeId,
    pub role: FieldDeviceRole,
    pub session_transport: FieldSessionTransport,
    pub session_id: Option<[u8; SESSION_ID_LENGTH_BYTES]>,
    pub descriptor: NodeDescriptor,
    pub display_name: Option<String>,
    pub config: MeshConfig,
    pub node: Option<FieldNodeStateMachine>,
    pub host: Option<FieldHostStateMachine>,
    pub host_node_id: Option<NodeId>,
    /// Runs host call solves outside this state's lock.
    pub solve_worker: CallSolveWorker,
    pub alignment: SessionClockAlignment,
    pub capture_anchor: CaptureClockAnchor,
    pub buffer: NodeRollingAudioBuffer,
    pub listener: ChirpRoundListener,
    pub geometry: ListenerGeometry,
    pub chirp_playback_pcm: Vec<u8>,
    /// Shared so detection runs outside the state lock (`finish_ready_rounds`).
    pub detector: Arc<FieldChirpDetector>,
    pub session_settings: DeviceSessionSettings,
    pub link_up: bool,
    pub admitted_peers: BTreeSet<u32>,
    /// Peers already reported as running another protocol minor (one
    /// notice each, not one per refused frame).
    pub other_protocol_minor_peers: BTreeSet<u32>,
    pub next_sender_sequence: u64,
    pub next_probe_id: u32,
    pub last_probe_local_ns: Option<i64>,
    pub last_hello_local_ns: Option<i64>,
    /// Joiner: Hellos sent since the last link-up that the host has not
    /// answered yet; `None` once answered (`mesh_device_lan`).
    pub unanswered_hellos_since_link_up: Option<u32>,
    pub next_emission_id: u64,
    pub absorbed_rounds_completed: u32,
    pub peer_board: PeerStatusBoard,
    pub last_local_round: Option<FieldLocalRoundStatus>,
    pub counters: DeviceCounters,
    pub classification: crate::mesh_device_classification::DeviceClassification,
    pub picture: crate::session_picture::SessionPictureBuilder,
    /// Readiness windows copied under the lock, measured after it is released.
    pub pending_readiness_measurements: Vec<minimappr_core::mesh::node_state_machine::PendingReadinessMeasurement>,
    pub motion: crate::mesh_device_motion::DeviceMotion,
}

impl DeviceState {
    pub(crate) fn envelope(&mut self, recipient: Option<u32>, payload: LanPayload) -> Vec<u8> {
        self.next_sender_sequence += 1;
        LanEnvelope {
            sender_node_id: self.node_id.0,
            recipient_node_id: recipient.unwrap_or(NodeId::BROADCAST.0),
            sender_sequence: self.next_sender_sequence,
            payload,
        }
        .encode()
    }

    pub(crate) fn session_ms(&mut self, local_ns: i64) -> Option<u64> {
        self.alignment.advance(local_ns);
        self.alignment.session_ms_at(local_ns)
    }

    /// Create the joiner's node once the host is known and the clock locked.
    pub(crate) fn ensure_joiner_node(&mut self, local_ns: i64, actions: &mut Vec<FieldDeviceAction>) {
        if self.node.is_some() || self.role != FieldDeviceRole::Joiner {
            return;
        }
        let (Some(host), Some(session_id), Some(session_ms)) = (self.host_node_id, self.session_id, self.session_ms(local_ns)) else {
            return;
        };
        let mut node = FieldNodeStateMachine::new(self.node_id, self.descriptor.clone(), SessionId(session_id), host, self.config.clone(), session_ms);
        node.display_name = self.display_name.clone();
        let load_failed = &self.classification.load_failed_classifier_model_ids;
        node.available_classifier_model_ids =
            self.session_settings.available_classifier_model_ids.iter().copied().filter(|model| !load_failed.contains(model)).collect();
        node.link.set_link_up(self.link_up, session_ms);
        self.node = Some(node);
        actions.push(FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionClockLocked });
    }

    fn tick_locked(&mut self, local_ns: i64) -> Vec<FieldDeviceAction> {
        let mut actions = self.lan_control_tick(local_ns);
        self.ensure_joiner_node(local_ns, &mut actions);
        let Some(session_ms) = self.session_ms(local_ns) else { return actions };
        let was_joined = self.joined();
        actions.extend(self.apply_finished_solves(session_ms));
        let node_actions = self.step_node(session_ms, NodeInput::Tick);
        let host_actions = self.step_host(session_ms, HostInput::Tick);
        actions.extend(self.apply_actions(session_ms, node_actions, host_actions));
        if !was_joined && self.joined() {
            actions.push(FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::JoinedSession });
        }
        actions
    }

    pub(crate) fn joined(&self) -> bool {
        self.node.as_ref().is_some_and(|node| node.mirror.head_sequence() > 0)
    }

    fn take_ready_rounds(&mut self, local_ns: i64) -> Vec<PlannedRound> {
        let clocks = ListenerClocks { alignment: &self.alignment, capture_anchor: &self.capture_anchor, buffer: &self.buffer, local_now_ns: local_ns };
        self.listener.take_ready_rounds(self.node_id, &self.geometry, &clocks)
    }

    fn report_round(&mut self, local_ns: i64, planned: PlannedRound, results: Vec<crate::chirp_round_listener::SlotSearchResult>) -> Vec<FieldDeviceAction> {
        let round = crate::chirp_round_listener::local_round_from_results(&planned, &results);
        self.counters.rounds_heard += 1;
        self.last_local_round = Some(crate::mesh_device_lan::local_round_status(&planned, &results, round.own_chirp_inaudible));
        let Some(session_ms) = self.session_ms(local_ns) else { return Vec::new() };
        let node_actions = self.step_node(session_ms, NodeInput::ChirpRoundHeard(round));
        self.apply_actions(session_ms, node_actions, Vec::new())
    }
}

#[derive(uniffi::Object)]
pub struct FieldMeshDevice {
    state: Mutex<DeviceState>,
}

impl FieldMeshDevice {
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, DeviceState> {
        self.state.lock().expect("mesh device mutex poisoned")
    }

    fn parse_session_id(bytes: &[u8]) -> Result<[u8; SESSION_ID_LENGTH_BYTES], FieldFfiError> {
        bytes.try_into().map_err(|_| FieldFfiError::InvalidArgument {
            detail: format!("session id must be {SESSION_ID_LENGTH_BYTES} bytes, got {}", bytes.len()),
        })
    }

    /// Steps that may produce chirp rounds or readiness measurements: plan
    /// under the lock, detect and measure outside it, report under it again.
    fn finish_ready_rounds(&self, local_ns: i64, mut actions: Vec<FieldDeviceAction>) -> Vec<FieldDeviceAction> {
        let (planned, self_path_length_m, detector) = {
            let mut state = self.lock();
            let path = state.geometry.self_path_length_m;
            (state.take_ready_rounds(local_ns), path, Arc::clone(&state.detector))
        };
        for round in planned {
            let results = run_searches(&round.jobs, &detector, self_path_length_m);
            actions.extend(self.lock().report_round(local_ns, round, results));
        }
        self.answer_pending_readiness(local_ns, &mut actions);
        actions
    }
}

#[uniffi::export]
impl FieldMeshDevice {
    /// `session_classifier_members` (host only): the enabled classifier
    /// members the session runs, e.g. `field_phone_chain_session_members`;
    /// `None` = the default phone chain's. A joiner adopts the host's.
    #[uniffi::constructor(default(session_classifier_members = None))]
    pub fn new(
        setup: FieldDeviceSetup,
        tuning: FieldMeshTuning,
        local_now_ns: i64,
        session_classifier_members: Option<Vec<FieldSessionClassifierMember>>,
    ) -> Result<Self, FieldFfiError> {
        let session_id = Self::parse_session_id(&setup.session_id)?;
        let has_session_id = session_id != [0; SESSION_ID_LENGTH_BYTES];
        let is_host = setup.role == FieldDeviceRole::Host;
        if is_host && !has_session_id {
            return Err(FieldFfiError::InvalidArgument { detail: "a host needs a non-zero session id".into() });
        }
        if !is_host && session_classifier_members.is_some() {
            return Err(FieldFfiError::InvalidArgument { detail: "only the host chooses session classifier members".into() });
        }
        let stage1_detection_modes = stage1_detection_modes_for_field_categories(&setup.reportable_sound_categories)?;
        if setup.rolling_buffer_seconds == 0 || setup.rolling_buffer_seconds > MAXIMUM_ROLLING_BUFFER_SECONDS {
            return Err(FieldFfiError::InvalidArgument {
                detail: format!("rolling buffer must be 1..={MAXIMUM_ROLLING_BUFFER_SECONDS} s, got {}", setup.rolling_buffer_seconds),
            });
        }
        // A host runs exactly what it publishes (whole-ms chirp duration);
        // a joiner runs its own tuning only until it adopts the host's.
        let host_settings = match is_host {
            true => {
                let members = session_classifier_members.unwrap_or_else(default_session_classifier_members);
                Some(session_settings_for_host(&tuning, &setup.reportable_sound_categories, &members)?)
            }
            false => None,
        };
        let running_tuning = match &host_settings {
            Some(settings) => tuning_with_session_chirp(&tuning, &settings.chirp)?,
            None => tuning.clone(),
        };
        let runtime = ChirpRuntime::build(&running_tuning, &setup.platform_name)?;
        let session_transport = setup.session_transport();
        let display_name = setup.display_name.clone().map(|name| name.trim().to_owned()).filter(|name| !name.is_empty());
        let available_classifier_model_ids = setup.available_classifier_model_ids.clone();
        let descriptor = NodeDescriptor {
            node_kind: NodeKind::Phone,
            platform_name: setup.platform_name.clone(),
            app_version: setup.app_version.clone(),
            capture_sample_rate_hz: PHONE_CAPTURE_SAMPLE_RATE_HZ,
            microphone_count: PHONE_MICROPHONE_COUNT,
            microphone_positions_body_frame_m: Vec::new(),
            can_classify: setup.can_classify,
            can_host: is_host,
            can_emit_chirps: setup.can_emit_chirps,
            has_pps_clock: false,
        };
        let node_id = NodeId(setup.node_id);
        let local_ms = (local_now_ns.max(0) / NANOSECONDS_PER_MILLISECOND) as u64;
        let (transport_preference, cell_link_quality) = session_transport.host_transport_policy_inputs();
        let mut session_settings = DeviceSessionSettings::new(tuning, available_classifier_model_ids.clone());
        let (host, node, host_actions) = match host_settings {
            Some(settings) => {
                let opening = HostSessionOpening {
                    host_node_id: node_id,
                    host_descriptor: descriptor.clone(),
                    host_display_name: display_name.clone(),
                    host_available_classifier_model_ids: available_classifier_model_ids.clone(),
                    session_settings: settings,
                };
                let (host, host_actions) = FieldHostStateMachine::new_session(opening, runtime.config.clone(), transport_preference, cell_link_quality, local_ms)
                    .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
                session_settings.adopted = host.session_settings.clone();
                let mut node = FieldNodeStateMachine::new(node_id, descriptor.clone(), SessionId(session_id), node_id, runtime.config.clone(), local_ms);
                node.display_name = display_name.clone();
                node.available_classifier_model_ids = available_classifier_model_ids;
                node.link.set_link_up(true, local_ms);
                (Some(host), Some(node), host_actions)
            }
            None => (None, None, Vec::new()),
        };
        let mut state = DeviceState {
            node_id,
            role: setup.role,
            session_transport,
            session_id: has_session_id.then_some(session_id),
            descriptor,
            display_name,
            node,
            host,
            host_node_id: is_host.then_some(node_id),
            solve_worker: CallSolveWorker::spawn(Box::new(runtime.localizer))?,
            alignment: if is_host { SessionClockAlignment::identity() } else { SessionClockAlignment::new(SessionClockAlignmentConfig::default()) },
            capture_anchor: CaptureClockAnchor::default(),
            buffer: NodeRollingAudioBuffer::new(
                setup.rolling_buffer_seconds as usize * PHONE_CAPTURE_SAMPLE_RATE_HZ as usize,
                &stage1_detection_modes,
            ),
            listener: ChirpRoundListener::default(),
            geometry: runtime.geometry,
            chirp_playback_pcm: runtime.chirp_playback_pcm,
            detector: runtime.detector,
            session_settings,
            link_up: is_host,
            admitted_peers: BTreeSet::new(),
            other_protocol_minor_peers: BTreeSet::new(),
            next_sender_sequence: 0,
            next_probe_id: 0,
            last_probe_local_ns: None,
            last_hello_local_ns: None,
            unanswered_hellos_since_link_up: None,
            next_emission_id: 0,
            absorbed_rounds_completed: 0,
            peer_board: PeerStatusBoard::default(),
            last_local_round: None,
            counters: DeviceCounters::default(),
            classification: crate::mesh_device_classification::DeviceClassification::new(PHONE_CAPTURE_SAMPLE_RATE_HZ),
            picture: crate::session_picture::SessionPictureBuilder::default(),
            pending_readiness_measurements: Vec::new(),
            motion: crate::mesh_device_motion::DeviceMotion::new(minimappr_core::mesh::device_motion::DeviceMotionConfig::default()),
            config: runtime.config,
        };
        // The host's opening announcements reach only its own node now;
        // joiners get the next periodic one.
        let _ = state.apply_actions(local_ms, Vec::new(), host_actions);
        Ok(Self { state: Mutex::new(state) })
    }

    pub fn push_capture_block(&self, first_device_sample_index: u64, pcm16_little_endian_bytes: Vec<u8>) -> Result<Vec<FieldStage1Event>, FieldFfiError> {
        let samples = pcm16_samples_from_little_endian_bytes(&pcm16_little_endian_bytes)?;
        Ok(self.lock().push_capture_block_scheduling_windows(first_device_sample_index, &samples))
    }

    /// `AudioRecord.getTimestamp` result on the same frame timeline as the
    /// device sample index (frames read since `startRecording`).
    pub fn report_capture_timestamp(&self, frame_position: u64, monotonic_ns: i64) {
        self.lock().capture_anchor.report(frame_position, monotonic_ns);
    }

    pub fn tick(&self, local_now_ns: i64) -> Vec<FieldDeviceAction> {
        let mut actions = self.lock().tick_locked(local_now_ns);
        actions.extend(self.expire_stale_motion(local_now_ns));
        self.finish_ready_rounds(local_now_ns, actions)
    }

    pub fn receive_envelope(&self, local_now_ns: i64, envelope: Vec<u8>) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let decoded = LanEnvelope::decode(&envelope)?;
        let actions = self.lock().receive_envelope_locked(local_now_ns, decoded)?;
        Ok(self.finish_ready_rounds(local_now_ns, actions))
    }

    pub fn set_transport_link_up(&self, local_now_ns: i64, link_up: bool) -> Vec<FieldDeviceAction> {
        let mut state = self.lock();
        state.note_transport_link(link_up);
        let Some(session_ms) = state.session_ms(local_now_ns) else { return Vec::new() };
        if state.role == FieldDeviceRole::Joiner {
            let node_actions = state.step_node(session_ms, NodeInput::TransportLinkChanged { link_up });
            return state.apply_actions(session_ms, node_actions, Vec::new());
        }
        Vec::new()
    }

    /// `played = false` when the slot could not be scheduled in time: the
    /// round reports "not emitted" and the host never mutes the phone.
    pub fn report_chirp_emission_outcome(&self, emission_id: u64, played: bool, first_frame_local_ns: i64) {
        let mut state = self.lock();
        if state.listener.record_emission_outcome(emission_id, EmissionOutcome { played, first_frame_local_ns }) {
            if played {
                state.counters.emissions_played += 1;
            } else {
                state.counters.emissions_skipped += 1;
            }
        }
    }

    /// Capture overrun or short read: invalidates the clock model.
    pub fn report_capture_gap(&self, local_now_ns: i64) -> Vec<FieldDeviceAction> {
        self.device_status(local_now_ns, DeviceStatusChange::CaptureGapReported)
    }

    pub fn report_thermal_headroom(&self, local_now_ns: i64, headroom_fraction: f32) -> Vec<FieldDeviceAction> {
        self.device_status(local_now_ns, DeviceStatusChange::ThermalHeadroom(headroom_fraction))
    }

    /// Rotation-vector attitude, sampled off the audio path (~1 Hz); the
    /// node attaches the latest fresh one to its round reports.
    /// `quaternion_wxyz`: body (x right, y up the screen, z out) → ENU, as
    /// `SensorManager.getQuaternionFromVector` returns it. North is magnetic
    /// unless `heading_is_true_north`. `heading_accuracy_rad`: the sensor's
    /// `values[4]`, `None` when it reports none.
    pub fn report_attitude(
        &self,
        local_now_ns: i64,
        quaternion_wxyz: Vec<f32>,
        heading_accuracy_rad: Option<f32>,
        heading_is_true_north: bool,
    ) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let body_to_east_north_up_wxyz: [f32; 4] = quaternion_wxyz.as_slice().try_into().map_err(|_| FieldFfiError::InvalidArgument {
            detail: format!("attitude quaternion needs 4 components, got {}", quaternion_wxyz.len()),
        })?;
        let attitude = DeviceAttitude { body_to_east_north_up_wxyz, heading_accuracy_rad, heading_is_true_north };
        Ok(self.device_status(local_now_ns, DeviceStatusChange::Attitude(attitude)))
    }

    /// Location fix (Android `Location`), forwarded only when the shell's
    /// accuracy gate passed: it anchors the layout to the map (host
    /// `gps_fixes`). The node keeps the latest and sends it in every
    /// heartbeat. `fix_local_ns` is the fix time on the MONOTONIC clock the
    /// capture anchor uses; it is mapped to a device sample here. A fix older
    /// than capture start is stamped at sample 0 (position at capture start:
    /// the layout anchor assumes a still phone). `altitude_m` `None` is sent
    /// as NaN (the wire field is not optional; nothing reads it yet).
    /// Dropped (empty actions) before the session clock exists.
    #[allow(clippy::too_many_arguments)]
    pub fn report_gnss_fix(
        &self,
        local_now_ns: i64,
        latitude_deg: f64,
        longitude_deg: f64,
        altitude_m: Option<f32>,
        horizontal_accuracy_m: f32,
        fix_local_ns: i64,
    ) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let coordinates_valid = latitude_deg.is_finite()
            && longitude_deg.is_finite()
            && (-MAXIMUM_LATITUDE_DEG..=MAXIMUM_LATITUDE_DEG).contains(&latitude_deg)
            && (-MAXIMUM_LONGITUDE_DEG..=MAXIMUM_LONGITUDE_DEG).contains(&longitude_deg);
        if !coordinates_valid || !(horizontal_accuracy_m.is_finite() && horizontal_accuracy_m > 0.0) {
            return Err(FieldFfiError::InvalidArgument {
                detail: format!("GNSS fix out of range: lat {latitude_deg}, lon {longitude_deg}, accuracy {horizontal_accuracy_m} m"),
            });
        }
        let sample_index = self.lock().capture_anchor.sample_index_at(fix_local_ns).ok_or_else(|| FieldFfiError::NotInSession {
            detail: "capture clock not anchored yet; resend the fix after capture starts".into(),
        })?;
        let fix = GnssFix {
            latitude_deg,
            longitude_deg,
            altitude_m: altitude_m.unwrap_or(f32::NAN),
            horizontal_accuracy_m,
            fix_device_sample_index: sample_index.max(0.0).round() as u64,
        };
        Ok(self.device_status(local_now_ns, DeviceStatusChange::GnssFix(fix)))
    }

    pub fn next_device_sample_index(&self) -> u64 {
        self.lock().buffer.next_device_sample_index()
    }

    pub fn sync_status(&self) -> crate::sync_status::FieldSyncStatus {
        self.lock().sync_status()
    }

    /// The session as this phone's event-log mirror shows it (poll next to
    /// `sync_status`); identical on host and joiners up to mirror lag.
    pub fn session_picture(&self, local_now_ns: i64) -> crate::session_picture::FieldSessionPicture {
        self.session_picture_in_slices(local_now_ns)
    }
}

const MAXIMUM_LATITUDE_DEG: f64 = 90.0;
const MAXIMUM_LONGITUDE_DEG: f64 = 180.0;

impl FieldMeshDevice {
    pub(crate) fn device_status(&self, local_now_ns: i64, change: DeviceStatusChange) -> Vec<FieldDeviceAction> {
        let mut state = self.lock();
        let Some(session_ms) = state.session_ms(local_now_ns) else { return Vec::new() };
        let node_actions = state.step_node(session_ms, NodeInput::DeviceStatus(change));
        state.apply_actions(session_ms, node_actions, Vec::new())
    }
}

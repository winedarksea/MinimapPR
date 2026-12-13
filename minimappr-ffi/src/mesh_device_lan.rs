//! Session-transport control on a device: Hello admission, link changes,
//! session-clock probes and echoes, inbound field frames, the relay's
//! session cap, and the status snapshot.
//!
//! Reconnect: the host's LAN server binds a socket to a node only when a
//! Hello arrives on it, and drops unicasts to an unbound node. So a joiner
//! says Hello again after every link-up, until its host answers, even
//! though it already knows the host (backing off, probes continuing).
//!
//! Admission (unsealed dev transport): the host answers every Hello with its
//! own, so a discovering joiner (zero session id) can adopt it, but accepts
//! field frames only from senders whose Hello carried the right session id.
//! A joiner accepts frames only from the host that answered it.
//!
//! Protocol minor gate: every phone in a session must run the same minor
//! (postcard cannot bridge two body layouts; `protocol::field_message`).
//! A field frame from a peer on another minor is dropped by its header,
//! before its body can fail to decode. A host answers such a peer's
//! `JoinRequest` with `KeyExchangeFlight::Rejected`, whose own header shows
//! the joiner the host's minor, and each side notices
//! `PeerRunsDifferentAppBuild` once per peer.

use minimappr_core::mesh::host_state_machine::HostInput;
use minimappr_core::mesh::message_routing::delivery_for;
use minimappr_core::mesh::node_state_machine::NodeInput;
use minimappr_core::mesh::session_clock_alignment::ClockProbeExchange;
use minimappr_core::protocol::session_messages::JoinCodeKeyExchange;
use minimappr_core::protocol::wire_codes::KeyExchangeFlight;
use minimappr_core::protocol::{
    decode_field_message_frame, decode_wire_header, peer_runs_same_protocol_minor, DecodedFrame, FieldMessage, NodeId, SessionId, WireHeader,
    JOIN_REQUEST_MESSAGE_KIND_ID,
};

use crate::chirp_round_listener::{PlannedRound, SlotSearchResult};
use crate::error::FieldFfiError;
use crate::lan_envelope::{LanEnvelope, LanPayload, LAN_PROTOCOL_VERSION, SESSION_ID_LENGTH_BYTES};
use crate::mesh_device::{DeviceState, FieldDeviceAction, FieldDeviceNotice, FieldMeshDevice};
use crate::sync_status::{FieldDeviceRole, FieldLocalRoundStatus, FieldMemberGnssFixStatus, FieldSlotArrivalStatus, FieldSyncStatus};

const NANOSECONDS_PER_MILLISECOND: i64 = 1_000_000;
const MICROSECONDS_PER_SECOND: f64 = 1e6;
/// Largest doubling exponent; keeps the shift in range (the cap binds long before).
const MAXIMUM_HELLO_BACKOFF_DOUBLINGS: u32 = 32;

/// Joiner Hello retries: a few at the base interval, then doubling up to a
/// cap. A Hello the host never answers (it restarted under a new session id)
/// must not burn the relay's message budget for the rest of the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JoinerHelloRetrySchedule {
    pub base_interval_ns: i64,
    pub attempts_at_base_interval: u32,
    pub maximum_interval_ns: i64,
}

impl JoinerHelloRetrySchedule {
    pub(crate) const DEFAULT: Self = Self {
        base_interval_ns: 1_000 * NANOSECONDS_PER_MILLISECOND,
        attempts_at_base_interval: 5,
        maximum_interval_ns: 60_000 * NANOSECONDS_PER_MILLISECOND,
    };

    /// Wait before the next Hello, given how many went unanswered.
    pub(crate) fn interval_after(&self, unanswered_hellos: u32) -> i64 {
        let doublings = unanswered_hellos.saturating_add(1).saturating_sub(self.attempts_at_base_interval).min(MAXIMUM_HELLO_BACKOFF_DOUBLINGS);
        self.base_interval_ns.saturating_mul(1_i64 << doublings).min(self.maximum_interval_ns)
    }
}

/// Fast probing until the window has enough exchanges, then a slow cadence
/// that keeps the lowest-RTT pick fresh as the two monotonic clocks drift.
const FAST_PROBE_INTERVAL_NS: i64 = 200 * NANOSECONDS_PER_MILLISECOND;
const SLOW_PROBE_INTERVAL_NS: i64 = 2_000 * NANOSECONDS_PER_MILLISECOND;
const FAST_PROBE_EXCHANGE_COUNT: u64 = 10;

pub(crate) fn local_round_status(planned: &PlannedRound, results: &[SlotSearchResult], own_chirp_inaudible: bool) -> FieldLocalRoundStatus {
    FieldLocalRoundStatus {
        round_id: planned.round_id,
        own_emission_played: planned.any_own_emission_played,
        own_chirp_inaudible,
        unsearchable_slot_count: planned.unsearchable_slot_count as u32,
        slots: results
            .iter()
            .map(|result| FieldSlotArrivalStatus {
                emitter_node_id: result.emitter_node_id.0,
                is_self: result.is_self,
                detected: result.detection.is_some(),
                snr_db: result.detection.map(|d| d.snr_db),
                doppler_skew_samples: result.detection.map(|d| d.doppler_skew_samples),
                peak_fraction: result.detection.map(|d| d.peak_fraction),
            })
            .collect(),
    }
}

impl DeviceState {
    fn hello_payload(&self) -> LanPayload {
        LanPayload::Hello {
            session_id: self.session_id.unwrap_or([0; SESSION_ID_LENGTH_BYTES]),
            node_id: self.node_id.0,
            protocol_version: LAN_PROTOCOL_VERSION,
            can_host: self.role == FieldDeviceRole::Host,
        }
    }

    /// Re-arms the joiner's Hello on a real down→up transition (module
    /// notes). A repeated link-up from the shell is not a new link: it keeps
    /// the Hello backoff rather than sending a Hello per call.
    pub(crate) fn note_transport_link(&mut self, link_up: bool) {
        let came_up = link_up && !self.link_up;
        self.link_up = link_up;
        if !link_up {
            self.last_hello_local_ns = None;
            self.unanswered_hellos_since_link_up = None;
        } else if came_up {
            self.last_hello_local_ns = None;
            self.unanswered_hellos_since_link_up = (self.role == FieldDeviceRole::Joiner).then_some(0);
        }
    }

    /// Joiner: Hello (backing off) until answered on this link, and clock
    /// probes to a known host meanwhile: a host that refuses the Hello must
    /// not freeze the clock alignment.
    pub(crate) fn lan_control_tick(&mut self, local_ns: i64) -> Vec<FieldDeviceAction> {
        let mut actions = Vec::new();
        if self.role != FieldDeviceRole::Joiner || !self.link_up {
            return actions;
        }
        let hello_pending = self.host_node_id.is_none() || self.unanswered_hellos_since_link_up.is_some();
        if hello_pending {
            let unanswered = self.unanswered_hellos_since_link_up.unwrap_or(0);
            let interval = JoinerHelloRetrySchedule::DEFAULT.interval_after(unanswered);
            if self.last_hello_local_ns.is_none_or(|last| local_ns - last >= interval) {
                self.last_hello_local_ns = Some(local_ns);
                self.unanswered_hellos_since_link_up = Some(unanswered.saturating_add(1));
                let envelope = self.envelope(None, self.hello_payload());
                actions.push(FieldDeviceAction::SendEnvelope { recipient_node_id: None, envelope, is_bulk_traffic: false });
            }
        }
        let Some(host) = self.host_node_id else { return actions };
        let interval = if self.alignment.accepted_exchange_count < FAST_PROBE_EXCHANGE_COUNT { FAST_PROBE_INTERVAL_NS } else { SLOW_PROBE_INTERVAL_NS };
        if self.last_probe_local_ns.is_none_or(|last| local_ns - last >= interval) {
            self.last_probe_local_ns = Some(local_ns);
            self.next_probe_id = self.next_probe_id.wrapping_add(1);
            let payload = LanPayload::ClockProbe { probe_id: self.next_probe_id, probe_sent_local_ns: local_ns };
            let envelope = self.envelope(Some(host.0), payload);
            actions.push(FieldDeviceAction::SendEnvelope { recipient_node_id: Some(host.0), envelope, is_bulk_traffic: false });
        }
        actions
    }

    pub(crate) fn receive_envelope_locked(&mut self, local_ns: i64, envelope: LanEnvelope) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let sender = envelope.sender_node_id;
        if sender == self.node_id.0 {
            return Ok(Vec::new());
        }
        let addressed_here = envelope.recipient_node_id == self.node_id.0 || envelope.recipient_node_id == NodeId::BROADCAST.0;
        if !addressed_here {
            return Ok(Vec::new());
        }
        let mut actions = Vec::new();
        match envelope.payload {
            LanPayload::Hello { session_id, node_id, .. } if node_id == sender => match self.role {
                FieldDeviceRole::Host => {
                    let own = self.session_id.expect("hosts always have a session id");
                    if session_id == own {
                        self.admitted_peers.insert(sender);
                    } else if session_id != [0; SESSION_ID_LENGTH_BYTES] {
                        self.counters.rejected_hellos += 1;
                        return Ok(actions);
                    }
                    let envelope = self.envelope(Some(sender), self.hello_payload());
                    actions.push(FieldDeviceAction::SendEnvelope { recipient_node_id: Some(sender), envelope, is_bulk_traffic: false });
                }
                FieldDeviceRole::Joiner => {
                    if self.session_id.is_some_and(|expected| expected != session_id) {
                        actions.push(FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionIdMismatch });
                        return Ok(actions);
                    }
                    let first_answer = self.session_id.is_none();
                    self.session_id = Some(session_id);
                    if self.host_node_id.is_none() {
                        self.host_node_id = Some(NodeId(sender));
                    }
                    if self.host_node_id == Some(NodeId(sender)) {
                        self.unanswered_hellos_since_link_up = None;
                    }
                    if first_answer {
                        // Re-introduce with the adopted id so the host admits us.
                        let envelope = self.envelope(Some(sender), self.hello_payload());
                        actions.push(FieldDeviceAction::SendEnvelope { recipient_node_id: Some(sender), envelope, is_bulk_traffic: false });
                    }
                    actions.extend(self.lan_control_tick(local_ns));
                }
            },
            LanPayload::Hello { .. } => {}
            LanPayload::ClockProbe { probe_id, probe_sent_local_ns } => {
                if self.role == FieldDeviceRole::Host {
                    let payload = LanPayload::ClockEcho { probe_id, probe_sent_local_ns, probe_received_host_ns: local_ns, echo_sent_host_ns: local_ns };
                    let envelope = self.envelope(Some(sender), payload);
                    actions.push(FieldDeviceAction::SendEnvelope { recipient_node_id: Some(sender), envelope, is_bulk_traffic: false });
                }
            }
            LanPayload::ClockEcho { probe_sent_local_ns, probe_received_host_ns, echo_sent_host_ns, .. } => {
                if self.host_node_id == Some(NodeId(sender)) {
                    self.alignment.add_exchange(ClockProbeExchange {
                        probe_sent_local_ns,
                        probe_received_host_ns,
                        echo_sent_host_ns,
                        echo_received_local_ns: local_ns,
                    });
                    self.ensure_joiner_node(local_ns, &mut actions);
                }
            }
            LanPayload::FieldFrame(frame) => {
                let admitted = match self.role {
                    FieldDeviceRole::Host => self.admitted_peers.contains(&sender),
                    FieldDeviceRole::Joiner => self.host_node_id == Some(NodeId(sender)),
                };
                if !admitted {
                    self.counters.dropped_unadmitted_frames += 1;
                    return Ok(actions);
                }
                actions.extend(self.deliver_field_frame(local_ns, NodeId(sender), &frame)?);
            }
        }
        Ok(actions)
    }

    fn relay_session_cap_reached(&mut self, local_ns: i64) -> Vec<FieldDeviceAction> {
        let Some(session_ms) = self.session_ms(local_ns) else { return Vec::new() };
        let host_actions = self.step_host(session_ms, HostInput::RelayRefusedSessionCap);
        self.apply_actions(session_ms, Vec::new(), host_actions)
    }

    /// The protocol minor gate (module notes).
    fn refuse_other_protocol_minor(&mut self, from: NodeId, header: WireHeader) -> Vec<FieldDeviceAction> {
        self.counters.refused_other_protocol_minor_frames += 1;
        let mut actions = Vec::new();
        if self.other_protocol_minor_peers.insert(from.0) {
            actions.push(FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::PeerRunsDifferentAppBuild });
        }
        let refusing_a_join = self.role == FieldDeviceRole::Host && header.message_kind_id == JOIN_REQUEST_MESSAGE_KIND_ID;
        let Some(session_id) = self.session_id.filter(|_| refusing_a_join) else { return actions };
        let refusal = FieldMessage::JoinCodeKeyExchange(JoinCodeKeyExchange {
            session_id: SessionId(session_id),
            joiner_attempt_id: 0,
            flight: KeyExchangeFlight::Rejected,
            payload: Vec::new(),
        });
        match refusal.encode_frame() {
            Ok(frame) => {
                let envelope = self.envelope(Some(from.0), LanPayload::FieldFrame(frame));
                actions.push(FieldDeviceAction::SendEnvelope { recipient_node_id: Some(from.0), envelope, is_bulk_traffic: false });
            }
            Err(_) => self.counters.encode_failures += 1,
        }
        actions
    }

    fn deliver_field_frame(&mut self, local_ns: i64, from: NodeId, frame: &[u8]) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let header = decode_wire_header(frame).map_err(|error| FieldFfiError::ProtocolFrame { detail: error.to_string() })?;
        if !peer_runs_same_protocol_minor(&header) {
            return Ok(self.refuse_other_protocol_minor(from, header));
        }
        let decoded = decode_field_message_frame(frame).map_err(|error| FieldFfiError::ProtocolFrame { detail: error.to_string() })?;
        let DecodedFrame::Known { message, .. } = decoded else { return Ok(Vec::new()) };
        let Some(session_ms) = self.session_ms(local_ns) else { return Ok(Vec::new()) };
        let delivery = delivery_for(&message);
        let host_actions = if delivery.to_host && self.host.is_some() {
            self.step_host(session_ms, HostInput::MessageReceived { from, message: message.clone() })
        } else {
            Vec::new()
        };
        let node_actions = if delivery.to_node { self.step_node(session_ms, NodeInput::MessageReceived { from, message }) } else { Vec::new() };
        Ok(self.apply_actions(session_ms, node_actions, host_actions))
    }

    pub(crate) fn sync_status(&self) -> FieldSyncStatus {
        let own_clock = self.node.as_ref().and_then(|node| node.own_clock_mapping());
        let host = self.host.as_ref();
        FieldSyncStatus {
            role: self.role,
            node_id: self.node_id.0,
            host_node_id: self.host_node_id.map(|node| node.0),
            session_id_hex: self.session_id.map(|id| id.iter().map(|byte| format!("{byte:02x}")).collect()).unwrap_or_default(),
            joined: self.joined(),
            session_clock_aligned: self.alignment.is_aligned(),
            session_clock_offset_ms: self.alignment.applied_offset_ns().map(|ns| ns as f64 / NANOSECONDS_PER_MILLISECOND as f64),
            session_clock_best_round_trip_ms: self.alignment.best_round_trip_ns().map(|ns| ns as f64 / NANOSECONDS_PER_MILLISECOND as f64),
            clock_probe_exchanges_accepted: self.alignment.accepted_exchange_count,
            own_clock_in_sync: self.node.as_ref().is_some_and(|node| node.clock_in_sync()),
            own_clock_offset_us: own_clock.map(|clock| clock.offset_s * MICROSECONDS_PER_SECOND),
            own_clock_rate_ppm: own_clock.map(|clock| clock.rate_offset * MICROSECONDS_PER_SECOND),
            capture_anchor_count: self.capture_anchor.anchor_count() as u32,
            capture_rate_offset_ppm: self.capture_anchor.rate_offset_ppm(),
            capture_anchor_residual_us: self.capture_anchor.residual_rms_ns().map(|ns| ns / 1e3),
            capture_gap_count: self.buffer.capture_gap_count(),
            rounds_started: host.map_or(0, |host| host.sync.rounds_started.len() as u32),
            rounds_completed: host.map_or(0, |host| host.sync.rounds_completed),
            rounds_heard: self.counters.rounds_heard,
            emissions_requested: self.counters.emissions_requested,
            emissions_played: self.counters.emissions_played,
            emissions_skipped: self.counters.emissions_skipped,
            muted_node_ids: host.map_or_else(Vec::new, |host| host.sync.muted_nodes.iter().map(|node| node.0).collect()),
            last_local_round: self.last_local_round.clone(),
            peers: self.peer_board.snapshot(),
            ranged_pairs: self.peer_board.pair_snapshot(),
            transport_unsealed: self.session_transport.carries_unsealed_envelopes(),
            member_gnss_fixes: host.map_or_else(Vec::new, |host| {
                host.membership
                    .members
                    .values()
                    .filter_map(|member| {
                        member.latest_gnss_fix.as_ref().map(|fix| FieldMemberGnssFixStatus {
                            node_id: member.node_id.0,
                            latitude_deg: fix.latitude_deg,
                            longitude_deg: fix.longitude_deg,
                            horizontal_accuracy_m: fix.horizontal_accuracy_m,
                            fix_device_sample_index: fix.fix_device_sample_index,
                        })
                    })
                    .collect()
            }),
        }
    }
}

#[uniffi::export]
impl FieldMeshDevice {
    /// `FieldRelayLinkEvent::RelaySessionCapReached`. Host: the transport
    /// policy leaves the relay (`host_transport_policy::on_relay_cap_reached`)
    /// and announces it. A joiner has no policy: no actions.
    pub fn report_relay_session_cap_reached(&self, local_now_ns: i64) -> Vec<FieldDeviceAction> {
        self.lock().relay_session_cap_reached(local_now_ns)
    }
}

#[cfg(test)]
#[path = "mesh_device_lan_tests.rs"]
mod tests;

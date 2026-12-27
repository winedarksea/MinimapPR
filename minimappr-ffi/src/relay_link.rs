//! `FieldRelayLink`: one phone's sans-IO link to the cloud relay (FFI v6).
//!
//! The relay carries the phone's ordinary LAN envelopes sealed with the
//! session key (`minimappr_transport::tunnelled_envelope_lane`), so
//! `FieldMeshDevice` runs unchanged: `SendEnvelope` actions go to
//! `queue_envelope`, `EnvelopeReceived` events go to `receive_envelope`,
//! and `LinkReadyChanged` drives `set_transport_link_up`.
//!
//! The shell owns the WebSocket, the HTTP client and the clock (any
//! monotonic milliseconds). Relay peer ids are node ids. The host mints the
//! session key here; a joiner obtains it through the SPAKE2 join-code
//! exchange on its first welcomed socket, before any envelope can flow.
//! Topology matches the LAN star: a joiner's broadcast goes to the host only.

use std::sync::Mutex;

use minimappr_core::protocol::SessionId;
use minimappr_core::session_crypto::SessionKey;
use minimappr_relay_wire::{ConnectionRefusalBody, FrameRejectionReason, RelayRole, BROADCAST_PEER_ID, CONNECTION_REFUSAL_HTTP_STATUS};
use minimappr_transport::join_code_exchange_over_relay::HostRelayJoinCodeResponder;
use minimappr_transport::tunnelled_envelope_lane::TunnelledEnvelopeDelivery;
use minimappr_transport::{FieldJoinCode, RelayClientEvent, RelayClientSession, RelayConnectionPhase, SealedPlaintextLane};
use rand_core::OsRng;

use crate::error::FieldFfiError;
use crate::lan_envelope::{read_lan_envelope_routing, SESSION_ID_LENGTH_BYTES};
use crate::relay_link_browser_peers::BrowserPeers;
use crate::relay_link_join_code::{InstalledHostJoinCode, JoinerExchangePhase, RelayLinkJoinCodeRole};
use crate::relay_link_types::{FieldHostJoinCode, FieldRelayConnectParameters, FieldRelayLinkEvent, FieldRelayLinkStatus, FieldRelayLinkTuning};

#[derive(Debug, Default)]
struct RelayLinkCounters {
    envelopes_queued: u64,
    envelopes_received: u64,
    envelopes_dropped_link_not_ready: u64,
    envelopes_dropped_sender_mismatch: u64,
    envelopes_withheld_from_browsers: u64,
    frames_rejected_by_relay: u64,
}

struct RelayLinkState {
    session: RelayClientSession,
    session_id: SessionId,
    join_code_role: RelayLinkJoinCodeRole,
    tuning: FieldRelayLinkTuning,
    host_present: bool,
    browser_peers: BrowserPeers,
    reported_ready: bool,
    /// Latched by a lifetime cap (typed connect refusal or capped frame):
    /// such a cap never resets within a session, so every reconnect would
    /// be a billed refused connect. Stops `reconnect_due` for good.
    relay_session_cap_reached: bool,
    counters: RelayLinkCounters,
}

fn relay_link_error(detail: impl std::fmt::Display) -> FieldFfiError {
    FieldFfiError::RelayLink { detail: detail.to_string() }
}

fn parse_session_id(bytes: &[u8]) -> Result<SessionId, FieldFfiError> {
    let id: [u8; SESSION_ID_LENGTH_BYTES] = bytes
        .try_into()
        .map_err(|_| FieldFfiError::InvalidArgument { detail: format!("session id must be {SESSION_ID_LENGTH_BYTES} bytes, got {}", bytes.len()) })?;
    if id == [0; SESSION_ID_LENGTH_BYTES] {
        return Err(FieldFfiError::InvalidArgument { detail: "a relayed session needs a non-zero session id".into() });
    }
    Ok(SessionId(id))
}

fn validate_node_id(node_id: u32) -> Result<(), FieldFfiError> {
    if node_id == 0 || node_id == BROADCAST_PEER_ID {
        return Err(FieldFfiError::InvalidArgument { detail: format!("node id {node_id} is reserved") });
    }
    Ok(())
}

fn parse_typed_join_code(typed_join_code: &str) -> Result<FieldJoinCode, FieldFfiError> {
    FieldJoinCode::parse(typed_join_code).map_err(|error| FieldFfiError::InvalidArgument { detail: format!("join code: {error}") })
}

/// `FrameRejectionReason` as its snake_case wire name.
fn rejection_reason_name(reason: &impl serde::Serialize) -> String {
    serde_json::to_string(reason).map(|quoted| quoted.trim_matches('"').to_owned()).unwrap_or_default()
}

impl RelayLinkState {
    fn welcomed(&self) -> bool {
        self.session.phase() == RelayConnectionPhase::Connected
    }

    fn link_ready(&self) -> bool {
        self.welcomed() && self.session.has_session_key() && (self.join_code_role.is_host() || self.host_present)
    }

    fn maybe_start_joiner_exchange(&mut self, restart_in_flight: bool) -> Vec<FieldRelayLinkEvent> {
        match self.session.host_peer_id() {
            Some(host_peer_id) if self.welcomed() && self.host_present => {
                self.join_code_role.joiner_start_exchange(&mut self.session, self.session_id, host_peer_id, restart_in_flight)
            }
            _ => Vec::new(),
        }
    }

    /// Translates every pending session event, then reports a readiness change.
    fn drain_session_events(&mut self) -> Vec<FieldRelayLinkEvent> {
        let mut events = Vec::new();
        while let Some(event) = self.session.poll_event() {
            self.translate(event, &mut events);
        }
        let ready = self.link_ready();
        if ready != self.reported_ready {
            self.reported_ready = ready;
            events.push(FieldRelayLinkEvent::LinkReadyChanged { ready });
        }
        events
    }

    fn translate(&mut self, event: RelayClientEvent, events: &mut Vec<FieldRelayLinkEvent>) {
        let is_host = self.join_code_role.is_host();
        match event {
            RelayClientEvent::Connected { host_peer_id, resumed, connected_peer_ids, .. } => {
                self.host_present = is_host || host_peer_id.is_some();
                self.browser_peers.on_connected(connected_peer_ids.as_deref());
                let connected_peer_ids = connected_peer_ids.unwrap_or_default();
                events.push(FieldRelayLinkEvent::Connected { resumed, host_present: self.host_present, connected_peer_ids });
                events.extend(self.maybe_start_joiner_exchange(true));
            }
            RelayClientEvent::Disconnected { reconnect_at_milliseconds } => {
                events.push(FieldRelayLinkEvent::Disconnected { reconnect_at_ms: reconnect_at_milliseconds });
            }
            RelayClientEvent::TunnelledEnvelopeReceived { sender, envelope } => {
                // The seal authenticates the relay sender; the envelope's own
                // sender field must agree or a member could speak for another.
                // Star topology as on the LAN: a joiner hears only the host.
                // The relay forwards member-to-member frames, so without this
                // any key holder could answer a fresh joiner's Hello first and
                // become its host, or forge host log appends.
                let sender_allowed = is_host || self.session.host_peer_id() == Some(sender.0);
                match read_lan_envelope_routing(envelope.clone()) {
                    Ok(routing) if sender_allowed && routing.sender_node_id == sender.0 => {
                        self.counters.envelopes_received += 1;
                        events.push(FieldRelayLinkEvent::EnvelopeReceived { envelope });
                    }
                    _ => self.counters.envelopes_dropped_sender_mismatch += 1,
                }
            }
            RelayClientEvent::FieldMessagePeerHeard { sender } => {
                if is_host && self.browser_peers.on_page_message(sender.0) {
                    events.push(FieldRelayLinkEvent::BrowserPeerRecognised { peer_id: sender.0 });
                }
            }
            RelayClientEvent::KeyExchangeFlightReceived { sender_peer_id, exchange } => {
                if is_host {
                    events.extend(self.join_code_role.host_answer_flight(&mut self.session, self.session_id, sender_peer_id, &exchange));
                } else if self.session.host_peer_id() == Some(sender_peer_id) {
                    events.extend(self.join_code_role.joiner_on_host_flight(&mut self.session, self.session_id, sender_peer_id, &exchange));
                }
            }
            RelayClientEvent::PeerJoined { peer_id, role } => {
                self.browser_peers.on_peer_joined(peer_id);
                events.push(FieldRelayLinkEvent::PeerJoined { peer_id });
                if role == RelayRole::Host && !is_host {
                    self.host_present = true;
                    // The host (re)joined: flights of an in-flight attempt
                    // may have been refused while it was away, and nothing
                    // else would ever restart it. A restart costs no guess.
                    events.extend(self.maybe_start_joiner_exchange(true));
                }
            }
            RelayClientEvent::PeerLeft { peer_id } => {
                self.browser_peers.on_peer_left(peer_id);
                if !is_host && self.session.host_peer_id() == Some(peer_id) {
                    self.host_present = false;
                }
                events.push(FieldRelayLinkEvent::PeerLeft { peer_id });
            }
            RelayClientEvent::FrameRejectedByRelay { reason, .. } => {
                self.counters.frames_rejected_by_relay += 1;
                events.push(FieldRelayLinkEvent::FrameRejectedByRelay { reason: rejection_reason_name(&reason) });
                if matches!(reason, FrameRejectionReason::SessionMessageCapReached | FrameRejectionReason::SessionByteCapReached) {
                    self.relay_session_cap_reached = true;
                    events.push(FieldRelayLinkEvent::RelaySessionCapReached);
                }
            }
            // Field-message lane only; this link never selects it.
            RelayClientEvent::MessageReceived { .. } | RelayClientEvent::UnknownMessageKindReceived { .. } => {}
        }
    }

    fn status(&self) -> FieldRelayLinkStatus {
        let inbound = self.session.inbound_statistics();
        let outbound = self.session.outbound_statistics();
        let (join_code_lookup, join_code_failed_attempts, join_code_exhausted) = match &self.join_code_role {
            RelayLinkJoinCodeRole::Host { installed: Some(code), .. } => {
                (Some(code.lookup_code.clone()), code.responder.failed_confirmations(), code.responder.is_exhausted())
            }
            _ => (None, 0, false),
        };
        FieldRelayLinkStatus {
            is_host: self.join_code_role.is_host(),
            local_peer_id: self.session.local_peer_id(),
            socket_welcomed: self.welcomed(),
            reconnect_at_ms: match self.session.phase() {
                RelayConnectionPhase::Disconnected { reconnect_at_milliseconds } => Some(reconnect_at_milliseconds),
                _ => None,
            },
            host_peer_id: self.session.host_peer_id(),
            host_present: self.host_present,
            session_key_installed: self.session.has_session_key(),
            link_ready: self.link_ready(),
            join_code_lookup,
            join_code_failed_attempts,
            join_code_exhausted,
            envelopes_queued: self.counters.envelopes_queued,
            envelopes_received: self.counters.envelopes_received,
            envelopes_dropped_link_not_ready: self.counters.envelopes_dropped_link_not_ready,
            envelopes_dropped_sender_mismatch: self.counters.envelopes_dropped_sender_mismatch,
            envelopes_withheld_from_browsers: self.counters.envelopes_withheld_from_browsers,
            relay_frames_received: inbound.frames_received,
            authentication_failures: inbound.authentication_failures,
            replays_dropped: inbound.replays_dropped,
            control_frames_sent: outbound.control_frames_sent,
            chunks_sent: outbound.clip_chunks_sent,
            chunked_envelopes_abandoned_late: outbound.clips_abandoned_late,
            partial_envelopes_abandoned: self.session.abandoned_partial_clip_count(),
            frames_rejected_by_relay: self.counters.frames_rejected_by_relay,
            relay_session_cap_reached: self.relay_session_cap_reached,
        }
    }
}

#[derive(uniffi::Object)]
pub struct FieldRelayLink {
    state: Mutex<RelayLinkState>,
}

impl FieldRelayLink {
    fn lock(&self) -> std::sync::MutexGuard<'_, RelayLinkState> {
        self.state.lock().expect("relay link mutex poisoned")
    }

    fn build(
        local_node_id: u32,
        session_id: SessionId,
        session_key: Option<&SessionKey>,
        join_code_role: RelayLinkJoinCodeRole,
        tuning: FieldRelayLinkTuning,
        initial_sender_sequence: u64,
    ) -> Result<Self, FieldFfiError> {
        validate_node_id(local_node_id)?;
        let session = RelayClientSession::with_sealed_plaintext_lane(
            tuning.transport_config()?,
            local_node_id,
            session_key.map(|key| (key, &session_id)),
            initial_sender_sequence,
            SealedPlaintextLane::TunnelledEnvelopes,
        );
        let state = RelayLinkState {
            session,
            session_id,
            join_code_role,
            tuning,
            host_present: false,
            browser_peers: BrowserPeers::default(),
            reported_ready: false,
            relay_session_cap_reached: false,
            counters: RelayLinkCounters::default(),
        };
        Ok(Self { state: Mutex::new(state) })
    }
}

#[uniffi::export]
impl FieldRelayLink {
    /// Host: mints the session key. `initial_sender_sequence` must exceed any
    /// this node id used earlier in the session (wall-clock ms is enough).
    #[uniffi::constructor]
    pub fn new_host(local_node_id: u32, session_id: Vec<u8>, tuning: FieldRelayLinkTuning, initial_sender_sequence: u64) -> Result<Self, FieldFfiError> {
        let session_id = parse_session_id(&session_id)?;
        let session_key = SessionKey::generate(&mut OsRng);
        let role = RelayLinkJoinCodeRole::Host {
            session_key: session_key.clone(),
            installed: None,
            maximum_failed_attempts: tuning.maximum_failed_join_code_attempts,
        };
        Self::build(local_node_id, session_id, Some(&session_key), role, tuning, initial_sender_sequence)
    }

    /// Joiner: `session_id` from `relay_parse_resolve_join_code_response`;
    /// the typed code's secret half stays in this object.
    #[uniffi::constructor]
    pub fn new_joiner(
        local_node_id: u32,
        session_id: Vec<u8>,
        typed_join_code: String,
        tuning: FieldRelayLinkTuning,
        initial_sender_sequence: u64,
    ) -> Result<Self, FieldFfiError> {
        let session_id = parse_session_id(&session_id)?;
        let role = RelayLinkJoinCodeRole::Joiner { join_code: parse_typed_join_code(&typed_join_code)?, phase: JoinerExchangePhase::NotStarted };
        Self::build(local_node_id, session_id, None, role, tuning, initial_sender_sequence)
    }

    /// Host: pairs a Worker lookup code with a fresh secret and starts
    /// answering joiners with it (replacing any earlier code and its count).
    pub fn host_install_join_code(&self, lookup_code: String, expires_at_unix_ms: u64) -> Result<FieldHostJoinCode, FieldFfiError> {
        let mut state = self.lock();
        let session_id = state.session_id;
        let maximum_pending = state.tuning.maximum_pending_join_code_exchanges as usize;
        let RelayLinkJoinCodeRole::Host { installed, maximum_failed_attempts, .. } = &mut state.join_code_role else {
            return Err(relay_link_error("only the host installs join codes"));
        };
        // Validates the lookup half with the joiner's parser.
        let join_code = FieldJoinCode::with_generated_secret(lookup_code, &mut OsRng);
        let normalized = parse_typed_join_code(&join_code.display_text())?;
        let responder = HostRelayJoinCodeResponder::new(normalized.secret_password_bytes(), session_id, *maximum_failed_attempts, maximum_pending);
        *installed = Some(InstalledHostJoinCode { lookup_code: normalized.lookup_code.clone(), responder, exhaustion_reported: false });
        Ok(FieldHostJoinCode {
            display_text: normalized.display_text(),
            lookup_code: normalized.lookup_code,
            expires_at_unix_ms,
            maximum_failed_attempts: *maximum_failed_attempts,
        })
    }

    /// Joiner: a corrected code after `JoinCodeRejected` (same socket;
    /// starts at once when welcomed with the host present).
    pub fn joiner_retry_join_code(&self, typed_join_code: String) -> Result<Vec<FieldRelayLinkEvent>, FieldFfiError> {
        let code = parse_typed_join_code(&typed_join_code)?;
        let mut state = self.lock();
        if !state.join_code_role.joiner_replace_code(code) {
            return Err(relay_link_error("only a joiner without the session key can retry a join code"));
        }
        let mut events = state.maybe_start_joiner_exchange(false);
        events.extend(state.drain_session_events());
        Ok(events)
    }

    pub fn connect_parameters(&self) -> FieldRelayConnectParameters {
        let parameters = self.lock().session.connection_parameters();
        FieldRelayConnectParameters { peer_id: parameters.peer_id, resume_token: parameters.resume_token }
    }

    /// While disconnected: true once the backoff delay has passed. Never
    /// after a lifetime cap (`status().relay_session_cap_reached`): the
    /// shell stops reconnecting.
    pub fn reconnect_due(&self, now_ms: u64) -> bool {
        let state = self.lock();
        !state.relay_session_cap_reached && state.session.reconnect_due(now_ms)
    }

    /// The upgrade succeeded; the relay's welcome text frame follows.
    pub fn on_socket_opened(&self) {
        self.lock().session.on_socket_opened();
    }

    /// Socket closed, failed or refused (also call it for a failed connect).
    pub fn on_socket_closed(&self, now_ms: u64) -> Vec<FieldRelayLinkEvent> {
        let mut state = self.lock();
        state.session.on_socket_closed(now_ms);
        state.drain_session_events()
    }

    /// The relay answered the upgrade with an HTTP status and body instead
    /// of 101. Only a typed lifetime cap (`ConnectionRefusalBody`: messages,
    /// peer bindings) reports `RelaySessionCapReached` and latches the link
    /// shut (no reconnect is ever due again); the live-socket cap and any
    /// other refusal back off and reconnect as usual.
    pub fn on_connect_refused(&self, http_status_code: u16, response_body: String, now_ms: u64) -> Vec<FieldRelayLinkEvent> {
        let mut state = self.lock();
        state.session.on_socket_closed(now_ms);
        let mut events = state.drain_session_events();
        let lifetime_cap = http_status_code == CONNECTION_REFUSAL_HTTP_STATUS
            && ConnectionRefusalBody::parse_reason(&response_body).is_some_and(|reason| reason.is_lifetime_session_cap());
        if lifetime_cap {
            state.relay_session_cap_reached = true;
            events.push(FieldRelayLinkEvent::RelaySessionCapReached);
        }
        events
    }

    pub fn on_text_frame(&self, text: String) -> Vec<FieldRelayLinkEvent> {
        let mut state = self.lock();
        state.session.on_text_frame(&text);
        state.drain_session_events()
    }

    pub fn on_binary_frame(&self, frame: Vec<u8>, now_ms: u64) -> Vec<FieldRelayLinkEvent> {
        let mut state = self.lock();
        state.session.on_binary_frame(&frame, now_ms);
        state.drain_session_events()
    }

    /// A `FieldDeviceAction::SendEnvelope`, unchanged. Dropped (and counted)
    /// while the link is not ready, like the LAN with no connection; an
    /// error means backpressure or a bad envelope.
    pub fn queue_envelope(&self, recipient_node_id: Option<u32>, envelope: Vec<u8>, is_bulk_traffic: bool, now_ms: u64) -> Result<(), FieldFfiError> {
        let mut state = self.lock();
        let routing = read_lan_envelope_routing(envelope.clone())?;
        if routing.sender_node_id != state.session.local_peer_id() {
            return Err(FieldFfiError::InvalidArgument { detail: "envelope sender is not this link's node id".into() });
        }
        if !state.link_ready() {
            state.counters.envelopes_dropped_link_not_ready += 1;
            return Ok(());
        }
        let recipient_peer_id = match (recipient_node_id, state.join_code_role.is_host()) {
            (Some(recipient), _) => recipient,
            (None, true) => BROADCAST_PEER_ID,
            (None, false) => state.session.host_peer_id().ok_or_else(|| relay_link_error("no host peer"))?,
        };
        let delivery = if is_bulk_traffic {
            TunnelledEnvelopeDelivery::Chunked { abandon_after_milliseconds: state.tuning.bulk_abandon_after_ms }
        } else if envelope.len() > state.tuning.maximum_unchunked_envelope_bytes as usize {
            TunnelledEnvelopeDelivery::Chunked { abandon_after_milliseconds: state.tuning.oversized_control_abandon_after_ms }
        } else {
            TunnelledEnvelopeDelivery::Control
        };
        let fits_one_frame = delivery == TunnelledEnvelopeDelivery::Control;
        let is_broadcast = recipient_peer_id == BROADCAST_PEER_ID;
        let is_useful = if is_broadcast {
            state.browser_peers.broadcast_is_useful(fits_one_frame)
        } else {
            !state.browser_peers.is_browser(recipient_peer_id)
        };
        if state.join_code_role.is_host() && !is_useful {
            state.counters.envelopes_withheld_from_browsers += 1;
            return Ok(());
        }
        state.session.send_tunnelled_envelope(recipient_peer_id, &envelope, delivery, now_ms).map_err(relay_link_error)?;
        state.counters.envelopes_queued += 1;
        if is_broadcast {
            state.browser_peers.on_broadcast_queued(fits_one_frame);
        }
        Ok(())
    }

    /// Next binary frame to write; call until `None` after every input and
    /// after each write completes (one frame in flight keeps control ahead
    /// of chunks).
    pub fn poll_transmit(&self, now_ms: u64) -> Result<Option<Vec<u8>>, FieldFfiError> {
        self.lock().session.poll_transmit(now_ms, &mut OsRng).map_err(relay_link_error)
    }

    pub fn status(&self) -> FieldRelayLinkStatus {
        self.lock().status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relay_link_types::default_field_relay_link_tuning;

    #[test]
    fn constructors_validate_their_inputs() {
        let tuning = default_field_relay_link_tuning();
        assert!(FieldRelayLink::new_host(0, vec![1; 16], tuning.clone(), 1).is_err());
        assert!(FieldRelayLink::new_host(5, vec![0; 16], tuning.clone(), 1).is_err());
        assert!(FieldRelayLink::new_joiner(5, vec![1; 16], "K7QX-12".into(), tuning.clone(), 1).is_err());
        let host = FieldRelayLink::new_host(5, vec![1; 16], tuning, 1).unwrap();
        let code = host.host_install_join_code("k7qx".into(), 99).unwrap();
        assert!(code.display_text.starts_with("K7QX-"));
        assert_eq!(host.status().join_code_lookup.as_deref(), Some("K7QX"));
        assert!(host.host_install_join_code("K7Q0".into(), 99).is_err(), "0 is outside the lookup alphabet");
    }

    #[test]
    fn envelopes_before_the_link_is_ready_are_dropped_and_counted() {
        let host = FieldRelayLink::new_host(5, vec![1; 16], default_field_relay_link_tuning(), 1).unwrap();
        let envelope = crate::lan_envelope::LanEnvelope {
            sender_node_id: 5,
            recipient_node_id: minimappr_core::protocol::NodeId::BROADCAST.0,
            sender_sequence: 1,
            payload: crate::lan_envelope::LanPayload::FieldFrame(vec![1]),
        }
        .encode();
        host.queue_envelope(None, envelope, false, 0).unwrap();
        assert_eq!(host.status().envelopes_dropped_link_not_ready, 1);
        assert_eq!(host.poll_transmit(0).unwrap(), None);
    }
}

#[cfg(test)]
#[path = "relay_link_browser_peer_tests.rs"]
mod browser_peer_tests;

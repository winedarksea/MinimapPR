//! Sans-IO relay client: one peer's view of a relayed session.
//!
//! The adapter (native tokio-tungstenite, or a browser WebSocket) owns the
//! socket and the clock and calls in:
//! - `connection_parameters()` -> peer id + resume token for the URL
//! - `on_socket_opened`, `on_text_frame`, `on_binary_frame`, `on_socket_closed`
//! - `poll_transmit(now, rng)` until `None`, one frame per socket write
//! - `poll_event()` for application events
//! - `reconnect_due(now)` while disconnected
//!
//! Delivery is at-most-once per connection for control frames: the relay
//! does not buffer for absent peers, and durable state rides the host's event
//! log (plan §Host handover). Clips are resent after a reconnect while inside
//! their deadline.

mod relay_client_inbound;

use std::collections::VecDeque;

use minimappr_core::protocol::session_messages::JoinCodeKeyExchange;
use minimappr_core::protocol::{
    FieldMessage, NodeId, SessionId,
};
use minimappr_core::session_crypto::{
    EnvelopeRouting, MessageSealer, ReplayWindow, SessionKey,
};
use minimappr_relay_wire::{
    encode_relay_frame, RelayControlNotice, RelayFrameHeader, RelayFrameKind,
};
use rand_core::{CryptoRng, RngCore};

use crate::clip_chunking::{split_payload_frame_into_chunks, ClipReassembler};
use crate::outbound_scheduler::{
    OutboundScheduler, OutboundSchedulerStatistics, QueuedControlFrame, ScheduledOutbound,
};
use crate::reconnect_backoff::ReconnectBackoff;
use crate::relay_client_events::{RelayClientError, RelayClientEvent, RelayClientInboundStatistics};
use crate::transport_config::RelayTransportConfig;
use crate::tunnelled_envelope_lane::encode_envelope_chunk_plaintext;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelayConnectionPhase {
    Disconnected { reconnect_at_milliseconds: u64 },
    AwaitingWelcome,
    Connected,
}

/// What the sealed plaintext of a `SealedEnvelope` relay frame is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealedPlaintextLane {
    /// An encoded `FieldMessage` frame (the Field PWA).
    FieldMessageFrames,
    /// An opaque application envelope (`tunnelled_envelope_lane`; phone app).
    TunnelledEnvelopes,
}

/// Values the adapter puts in the connect URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayConnectParameters {
    pub peer_id: u32,
    pub resume_token: Option<String>,
}

pub struct RelayClientSession {
    config: RelayTransportConfig,
    sealed_plaintext_lane: SealedPlaintextLane,
    /// Request id of the next chunked tunnelled envelope.
    next_tunnelled_transfer_id: u32,
    local_peer_id: u32,
    host_peer_id: Option<u32>,
    sealer: Option<MessageSealer>,
    next_sender_sequence: u64,
    replay_window: ReplayWindow,
    scheduler: OutboundScheduler,
    reassembler: ClipReassembler,
    pending_events: VecDeque<RelayClientEvent>,
    phase: RelayConnectionPhase,
    resume_token: Option<String>,
    has_connected_before: bool,
    backoff: ReconnectBackoff,
    inbound_statistics: RelayClientInboundStatistics,
}

impl RelayClientSession {
    /// `initial_sender_sequence` must exceed any sequence this peer id used
    /// earlier in the session (receivers' replay windows remember them); a
    /// shell restarting mid-session should persist it or derive it from time.
    pub fn new(
        config: RelayTransportConfig,
        local_peer_id: u32,
        session_key_and_id: Option<(&SessionKey, &SessionId)>,
        initial_sender_sequence: u64,
    ) -> Self {
        Self::with_sealed_plaintext_lane(
            config,
            local_peer_id,
            session_key_and_id,
            initial_sender_sequence,
            SealedPlaintextLane::FieldMessageFrames,
        )
    }

    /// As `new`, choosing the sealed plaintext lane. Tunnelled transfer ids
    /// start from the low bits of `initial_sender_sequence` for the same
    /// reason the sequence must grow: a restarted peer reusing its peer id
    /// must not collide with transfers receivers remember as complete.
    pub fn with_sealed_plaintext_lane(
        config: RelayTransportConfig,
        local_peer_id: u32,
        session_key_and_id: Option<(&SessionKey, &SessionId)>,
        initial_sender_sequence: u64,
        sealed_plaintext_lane: SealedPlaintextLane,
    ) -> Self {
        Self {
            sealed_plaintext_lane,
            next_tunnelled_transfer_id: initial_sender_sequence as u32,
            scheduler: OutboundScheduler::new(&config),
            reassembler: ClipReassembler::new(&config),
            backoff: ReconnectBackoff::new(&config),
            config,
            local_peer_id,
            host_peer_id: None,
            sealer: session_key_and_id.map(|(key, id)| MessageSealer::new(key, id)),
            next_sender_sequence: initial_sender_sequence,
            replay_window: ReplayWindow::default(),
            pending_events: VecDeque::new(),
            phase: RelayConnectionPhase::Disconnected {
                reconnect_at_milliseconds: 0,
            },
            resume_token: None,
            has_connected_before: false,
            inbound_statistics: RelayClientInboundStatistics::default(),
        }
    }

    /// Installs the key a code joiner obtained through the exchange.
    pub fn install_session_key(&mut self, session_key: &SessionKey, session_id: &SessionId) {
        self.sealer = Some(MessageSealer::new(session_key, session_id));
    }

    pub fn local_peer_id(&self) -> u32 {
        self.local_peer_id
    }

    pub fn sealed_plaintext_lane(&self) -> SealedPlaintextLane {
        self.sealed_plaintext_lane
    }

    pub fn has_session_key(&self) -> bool {
        self.sealer.is_some()
    }

    pub fn config(&self) -> &RelayTransportConfig {
        &self.config
    }

    pub(crate) fn scheduler_mut(&mut self) -> &mut OutboundScheduler {
        &mut self.scheduler
    }

    pub(crate) fn reassembler_mut(&mut self) -> &mut ClipReassembler {
        &mut self.reassembler
    }

    pub(crate) fn inbound_statistics_mut(&mut self) -> &mut RelayClientInboundStatistics {
        &mut self.inbound_statistics
    }

    pub(crate) fn push_event(&mut self, event: RelayClientEvent) {
        self.pending_events.push_back(event);
    }

    pub(crate) fn take_tunnelled_transfer_id(&mut self) -> u32 {
        let transfer_id = self.next_tunnelled_transfer_id;
        self.next_tunnelled_transfer_id = transfer_id.wrapping_add(1);
        transfer_id
    }

    pub fn host_peer_id(&self) -> Option<u32> {
        self.host_peer_id
    }

    pub fn phase(&self) -> RelayConnectionPhase {
        self.phase
    }

    pub fn inbound_statistics(&self) -> RelayClientInboundStatistics {
        self.inbound_statistics
    }

    pub fn outbound_statistics(&self) -> OutboundSchedulerStatistics {
        self.scheduler.statistics()
    }

    pub fn abandoned_partial_clip_count(&self) -> u64 {
        self.reassembler.abandoned_partial_clip_count()
    }

    pub fn connection_parameters(&self) -> RelayConnectParameters {
        RelayConnectParameters {
            peer_id: self.local_peer_id,
            resume_token: self.resume_token.clone(),
        }
    }

    pub fn reconnect_due(&self, now_milliseconds: u64) -> bool {
        matches!(self.phase, RelayConnectionPhase::Disconnected { reconnect_at_milliseconds }
            if now_milliseconds >= reconnect_at_milliseconds)
    }

    pub fn on_socket_opened(&mut self) {
        self.phase = RelayConnectionPhase::AwaitingWelcome;
    }

    /// Socket closed or failed to open; schedules the next attempt.
    pub fn on_socket_closed(&mut self, now_milliseconds: u64) {
        let reconnect_at_milliseconds = now_milliseconds + self.backoff.next_delay_milliseconds();
        self.phase = RelayConnectionPhase::Disconnected {
            reconnect_at_milliseconds,
        };
        self.pending_events.push_back(RelayClientEvent::Disconnected {
            reconnect_at_milliseconds,
        });
    }

    pub fn poll_event(&mut self) -> Option<RelayClientEvent> {
        self.pending_events.pop_front()
    }

    /// Queues a sealed message at control priority.
    pub fn send_message(
        &mut self,
        recipient: NodeId,
        message: &FieldMessage,
    ) -> Result<(), RelayClientError> {
        self.require_field_message_lane()?;
        if self.sealer.is_none() {
            return Err(RelayClientError::NoSessionKeyYet);
        }
        let plaintext_field_frame = message
            .encode_frame()
            .map_err(|error| RelayClientError::EncodeFailed(error.0))?;
        self.scheduler.enqueue_control(QueuedControlFrame {
            recipient_peer_id: recipient.0,
            relay_frame_kind: RelayFrameKind::SealedEnvelope,
            plaintext_field_frame,
        })?;
        Ok(())
    }

    fn require_field_message_lane(&self) -> Result<(), RelayClientError> {
        if self.sealed_plaintext_lane == SealedPlaintextLane::FieldMessageFrames {
            Ok(())
        } else {
            Err(RelayClientError::WrongSealedPlaintextLane)
        }
    }

    /// Queues an unsealed join-code flight at control priority.
    pub fn send_key_exchange_flight(
        &mut self,
        recipient_peer_id: u32,
        exchange: JoinCodeKeyExchange,
    ) -> Result<(), RelayClientError> {
        let plaintext_field_frame = FieldMessage::JoinCodeKeyExchange(exchange)
            .encode_frame()
            .map_err(|error| RelayClientError::EncodeFailed(error.0))?;
        self.scheduler.enqueue_control(QueuedControlFrame {
            recipient_peer_id,
            relay_frame_kind: RelayFrameKind::JoinCodeKeyExchange,
            plaintext_field_frame,
        })?;
        Ok(())
    }

    /// Drops every queued, not yet written join-code flight (a joiner
    /// restarting its attempt; the host's replies are per attempt id).
    pub fn discard_queued_key_exchange_flights(&mut self) {
        self.scheduler.discard_control_frames_of_kind(RelayFrameKind::JoinCodeKeyExchange);
    }

    /// Chunks a `ClipPayload`/`TapToHearPayload` below control traffic; it is
    /// abandoned if not fully sent within `abandon_after_milliseconds`
    /// (`None`: the config default; pass `ClipRequest::abandon_after_milliseconds`).
    pub fn send_clip_payload(
        &mut self,
        recipient: NodeId,
        clip_message: &FieldMessage,
        abandon_after_milliseconds: Option<u64>,
        now_milliseconds: u64,
    ) -> Result<(), RelayClientError> {
        self.require_field_message_lane()?;
        if self.sealer.is_none() {
            return Err(RelayClientError::NoSessionKeyYet);
        }
        let request_id = match clip_message {
            FieldMessage::ClipPayload(payload) => payload.request_id,
            FieldMessage::TapToHearPayload(payload) => payload.request_id,
            _ => return Err(RelayClientError::NotAClipPayloadMessage),
        };
        let payload_frame = clip_message
            .encode_frame()
            .map_err(|error| RelayClientError::EncodeFailed(error.0))?;
        let chunks = split_payload_frame_into_chunks(
            request_id,
            NodeId(self.local_peer_id),
            &payload_frame,
            self.config.clip_chunk_body_bytes,
        )?;
        let lifetime = abandon_after_milliseconds
            .unwrap_or(self.config.default_clip_abandon_after_milliseconds);
        self.scheduler
            .enqueue_clip(recipient.0, chunks, now_milliseconds.saturating_add(lifetime))?;
        Ok(())
    }

    /// Next relay frame to write, or `None` (nothing queued / not connected).
    pub fn poll_transmit(
        &mut self,
        now_milliseconds: u64,
        random_source: &mut (impl RngCore + CryptoRng),
    ) -> Result<Option<Vec<u8>>, RelayClientError> {
        if self.phase != RelayConnectionPhase::Connected {
            self.scheduler.abandon_late_clips(now_milliseconds);
            return Ok(None);
        }
        let Some(scheduled) = self.scheduler.next_outbound(now_milliseconds) else {
            return Ok(None);
        };
        let (recipient_peer_id, kind, plaintext) = match scheduled {
            ScheduledOutbound::Control(frame) => (
                frame.recipient_peer_id,
                frame.relay_frame_kind,
                frame.plaintext_field_frame,
            ),
            ScheduledOutbound::ClipChunk {
                recipient_peer_id,
                chunk,
            } => (
                recipient_peer_id,
                RelayFrameKind::SealedEnvelope,
                match self.sealed_plaintext_lane {
                    SealedPlaintextLane::FieldMessageFrames => FieldMessage::ClipPayloadChunk(chunk)
                        .encode_frame()
                        .map_err(|error| RelayClientError::EncodeFailed(error.0))?,
                    SealedPlaintextLane::TunnelledEnvelopes => encode_envelope_chunk_plaintext(&chunk),
                },
            ),
        };
        let body = match kind {
            RelayFrameKind::JoinCodeKeyExchange => plaintext,
            RelayFrameKind::SealedEnvelope => {
                let sealer = self.sealer.as_ref().ok_or(RelayClientError::NoSessionKeyYet)?;
                let routing = EnvelopeRouting {
                    sender_node_id: NodeId(self.local_peer_id),
                    recipient_node_id: NodeId(recipient_peer_id),
                    sender_sequence: self.next_sender_sequence,
                };
                self.next_sender_sequence += 1;
                sealer
                    .seal(routing, &plaintext, random_source)
                    .map_err(|_| RelayClientError::SealFailed)?
            }
        };
        let header = RelayFrameHeader {
            kind,
            sender_peer_id: self.local_peer_id,
            recipient_peer_id,
        };
        Ok(Some(encode_relay_frame(&header, &body)))
    }

    pub fn on_text_frame(&mut self, text: &str) {
        let Ok(notice) = RelayControlNotice::from_json(text) else {
            self.inbound_statistics.unparseable_control_notices += 1;
            return;
        };
        let event = match notice {
            RelayControlNotice::Welcome {
                peer_id,
                role,
                resume_token,
                host_peer_id,
                usage,
                limits,
                connected_peer_ids,
            } => {
                let resumed = self.has_connected_before;
                self.has_connected_before = true;
                self.resume_token = Some(resume_token);
                self.host_peer_id = host_peer_id;
                self.phase = RelayConnectionPhase::Connected;
                self.backoff.reset();
                self.scheduler.rewind_clips_after_reconnect();
                RelayClientEvent::Connected {
                    peer_id,
                    role,
                    host_peer_id,
                    usage,
                    limits,
                    resumed,
                    connected_peer_ids,
                }
            }
            RelayControlNotice::PeerJoined { peer_id, role } => {
                if role == minimappr_relay_wire::RelayRole::Host {
                    self.host_peer_id = Some(peer_id);
                }
                RelayClientEvent::PeerJoined { peer_id, role }
            }
            RelayControlNotice::PeerLeft { peer_id } => RelayClientEvent::PeerLeft { peer_id },
            RelayControlNotice::FrameRejected {
                reason,
                recipient_peer_id,
            } => RelayClientEvent::FrameRejectedByRelay {
                reason,
                recipient_peer_id,
            },
        };
        self.pending_events.push_back(event);
    }
}

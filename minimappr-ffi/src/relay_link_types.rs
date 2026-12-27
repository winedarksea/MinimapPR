//! Records and events of `FieldRelayLink` (FFI v6).

use minimappr_core::session_crypto::DEFAULT_MAXIMUM_FAILED_CONFIRMATIONS;
use minimappr_transport::RelayTransportConfig;

use crate::error::FieldFfiError;

/// Relay link knobs (AGENTS.md: no magic numbers in the shell either).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldRelayLinkTuning {
    /// Envelope bytes per chunk of a chunked envelope (relay frame cap is
    /// 64 KiB; small chunks keep control frames from waiting behind a clip).
    pub chunk_body_bytes: u32,
    /// Non-bulk envelopes larger than this are chunked too (below control
    /// priority, with `oversized_control_abandon_after_ms`).
    pub maximum_unchunked_envelope_bytes: u32,
    /// Bulk (clip) envelopes not fully sent within this are abandoned.
    pub bulk_abandon_after_ms: u64,
    pub oversized_control_abandon_after_ms: u64,
    pub reassembly_abandon_after_ms: u64,
    pub maximum_reassembled_envelope_bytes: u32,
    /// Control envelopes queued before `queue_envelope` reports backpressure.
    pub maximum_queued_control_envelopes: u32,
    pub maximum_queued_chunked_bytes: u32,
    /// Wrong join-code confirmations before the host retires the code.
    pub maximum_failed_join_code_attempts: u32,
    pub maximum_pending_join_code_exchanges: u32,
    pub reconnect_initial_backoff_ms: u64,
    pub reconnect_maximum_backoff_ms: u64,
}

/// Field values (the relay transport's defaults; five wrong codes retire one).
#[uniffi::export]
pub fn default_field_relay_link_tuning() -> FieldRelayLinkTuning {
    let transport = RelayTransportConfig::default();
    FieldRelayLinkTuning {
        chunk_body_bytes: transport.clip_chunk_body_bytes as u32,
        maximum_unchunked_envelope_bytes: DEFAULT_MAXIMUM_UNCHUNKED_ENVELOPE_BYTES,
        bulk_abandon_after_ms: transport.default_clip_abandon_after_milliseconds,
        oversized_control_abandon_after_ms: DEFAULT_OVERSIZED_CONTROL_ABANDON_AFTER_MS,
        reassembly_abandon_after_ms: transport.reassembly_abandon_after_milliseconds,
        maximum_reassembled_envelope_bytes: transport.maximum_reassembled_clip_bytes as u32,
        maximum_queued_control_envelopes: transport.maximum_queued_control_frames as u32,
        maximum_queued_chunked_bytes: transport.maximum_queued_clip_bytes as u32,
        maximum_failed_join_code_attempts: DEFAULT_MAXIMUM_FAILED_CONFIRMATIONS,
        maximum_pending_join_code_exchanges: transport.maximum_pending_join_code_exchanges as u32,
        reconnect_initial_backoff_ms: transport.reconnect_initial_backoff_milliseconds,
        reconnect_maximum_backoff_ms: transport.reconnect_maximum_backoff_milliseconds,
    }
}

/// A quarter of the relay's 64 KiB frame cap: whole envelopes this big
/// already hold the socket for a while on a weak uplink.
const DEFAULT_MAXIMUM_UNCHUNKED_ENVELOPE_BYTES: u32 = 16 * 1024;
/// Large control envelopes (event-log catch-up) matter longer than clips.
const DEFAULT_OVERSIZED_CONTROL_ABANDON_AFTER_MS: u64 = 30_000;

impl FieldRelayLinkTuning {
    pub(crate) fn transport_config(&self) -> Result<RelayTransportConfig, FieldFfiError> {
        if self.chunk_body_bytes == 0 || self.maximum_unchunked_envelope_bytes == 0 || self.maximum_failed_join_code_attempts == 0 {
            return Err(FieldFfiError::InvalidArgument {
                detail: "relay tuning: chunk size, unchunked limit and join-code attempts must be non-zero".into(),
            });
        }
        let defaults = RelayTransportConfig::default();
        Ok(RelayTransportConfig {
            clip_chunk_body_bytes: self.chunk_body_bytes as usize,
            maximum_queued_control_frames: self.maximum_queued_control_envelopes as usize,
            maximum_queued_clip_bytes: self.maximum_queued_chunked_bytes as usize,
            default_clip_abandon_after_milliseconds: self.bulk_abandon_after_ms,
            reassembly_abandon_after_milliseconds: self.reassembly_abandon_after_ms,
            maximum_reassembled_clip_bytes: self.maximum_reassembled_envelope_bytes as usize,
            maximum_pending_join_code_exchanges: self.maximum_pending_join_code_exchanges as usize,
            reconnect_initial_backoff_milliseconds: self.reconnect_initial_backoff_ms,
            reconnect_maximum_backoff_milliseconds: self.reconnect_maximum_backoff_ms,
            ..defaults
        })
    }
}

/// Feed to `relay_connect_path_and_query` before every (re)connect.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldRelayConnectParameters {
    /// This phone's node id (relay peer ids are node ids).
    pub peer_id: u32,
    /// Set after the first welcome; rebinds the peer id on reconnect.
    pub resume_token: Option<String>,
}

/// What the host shows: `display_text` is read aloud or typed by joiners.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldHostJoinCode {
    pub display_text: String,
    pub lookup_code: String,
    pub expires_at_unix_ms: u64,
    pub maximum_failed_attempts: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FieldRelayLinkEvent {
    /// The relay welcomed the socket. `host_present`: a host socket is bound.
    /// `connected_peer_ids`: every other peer connected right now (peers that
    /// stayed up across this socket's drop send no fresh `PeerJoined`).
    Connected { resumed: bool, host_present: bool, connected_peer_ids: Vec<u32> },
    /// Socket gone; call `reconnect_due` and reconnect at `reconnect_at_ms`.
    Disconnected { reconnect_at_ms: u64 },
    /// Map to `FieldMeshDevice::set_transport_link_up(ready)`. Host: welcomed.
    /// Joiner: welcomed, holding the session key, and the host is connected.
    LinkReadyChanged { ready: bool },
    /// Hand to `FieldMeshDevice::receive_envelope` unchanged.
    EnvelopeReceived { envelope: Vec<u8> },
    PeerJoined { peer_id: u32 },
    PeerLeft { peer_id: u32 },
    /// Host: this peer has the Field web page open, not the app. Nothing can
    /// be shared with it, so do not count it as a phone. Said once per peer id.
    BrowserPeerRecognised { peer_id: u32 },
    /// Joiner: the SPAKE2 flights to the host began (again after a reconnect).
    JoinCodeExchangeStarted,
    /// Joiner: the code was right; the session key is installed.
    JoinCodeAccepted,
    /// Joiner: wrong code or a retired code. No automatic retry: call
    /// `joiner_retry_join_code` with a corrected code. `remaining_attempts`
    /// is `None`: the host does not reveal its budget on the wire.
    JoinCodeRejected { remaining_attempts: Option<u32> },
    /// Host: a joiner confirmed with a wrong code.
    HostJoinAttemptFailed { failed_attempts: u32, maximum_failed_attempts: u32 },
    /// Host: the code is retired; revoke it, issue a new lookup over HTTP
    /// and call `host_install_join_code` again.
    HostJoinCodeExhausted,
    /// Host: a joiner obtained the session key by code.
    HostAdmittedJoinerByCode { peer_id: u32 },
    /// The relay dropped one of our frames (snake_case reason, for logs).
    FrameRejectedByRelay { reason: String },
    /// The relay refuses this session for a lifetime usage cap: a typed
    /// connect refusal (`on_connect_refused`: messages, peer bindings) or a
    /// session message/byte cap frame rejection. Neither cap resets within a session, so the relay is done
    /// for it. Map to `FieldMeshDevice::report_relay_session_cap_reached`.
    RelaySessionCapReached,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldRelayLinkStatus {
    pub is_host: bool,
    pub local_peer_id: u32,
    pub socket_welcomed: bool,
    pub reconnect_at_ms: Option<u64>,
    pub host_peer_id: Option<u32>,
    pub host_present: bool,
    pub session_key_installed: bool,
    pub link_ready: bool,
    /// Host: the installed code's lookup half and wrong attempts so far.
    pub join_code_lookup: Option<String>,
    pub join_code_failed_attempts: u32,
    pub join_code_exhausted: bool,
    pub envelopes_queued: u64,
    pub envelopes_received: u64,
    /// Dropped by `queue_envelope` while the link was not ready (LAN parity:
    /// durable state rides the event log, which catches up on rejoin).
    pub envelopes_dropped_link_not_ready: u64,
    /// Authentic envelopes whose inner sender is not the relay sender, or
    /// (joiner) whose relay sender is not the host.
    pub envelopes_dropped_sender_mismatch: u64,
    /// Host: not sent because only browsers would have received them.
    pub envelopes_withheld_from_browsers: u64,
    pub relay_frames_received: u64,
    pub authentication_failures: u64,
    pub replays_dropped: u64,
    pub control_frames_sent: u64,
    pub chunks_sent: u64,
    pub chunked_envelopes_abandoned_late: u64,
    pub partial_envelopes_abandoned: u64,
    pub frames_rejected_by_relay: u64,
    /// A lifetime usage cap was reached: the link never reconnects again
    /// this session (`reconnect_due` stays false); the shell's loop exits.
    pub relay_session_cap_reached: bool,
}

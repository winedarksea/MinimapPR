//! Per-session relay budget. Every inbound WebSocket message is a billed
//! Durable Object request, so the relay caps messages and bytes per session
//! (plan §Online relay, Cost) instead of letting one runaway client or a
//! code-holding stranger spend the month's allowance.

use serde::{Deserialize, Serialize};

use crate::relay_routing_policy::FrameRejectionReason;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRelayLimits {
    pub maximum_inbound_messages_per_session: u64,
    pub maximum_inbound_bytes_per_session: u64,
    pub maximum_frame_bytes: u64,
    pub maximum_connections_per_session: u32,
    /// Distinct peer ids a session may ever bind. Bindings outlive their
    /// sockets (they guard resume), so without this a token holder could
    /// connect/close under fresh peer ids forever, growing object storage.
    pub maximum_peer_bindings_per_session: u32,
}

/// What a session has consumed so far (persisted by the Durable Object).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionUsageCounters {
    pub inbound_messages: u64,
    pub inbound_bytes: u64,
    #[serde(default)]
    pub peer_bindings: u32,
}

/// Why the relay refused a WebSocket connect that presented a valid token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionRefusalReason {
    SessionMessageCapReached,
    PeerBindingCapReached,
    /// Too many live sockets right now; frees up as sockets close.
    SessionConnectionCapReached,
}

impl ConnectionRefusalReason {
    /// True for caps that never reset within a session: the relay is done
    /// for it. The live-socket cap is not one (retry with backoff).
    pub fn is_lifetime_session_cap(self) -> bool {
        match self {
            Self::SessionMessageCapReached | Self::PeerBindingCapReached => true,
            Self::SessionConnectionCapReached => false,
        }
    }
}

/// HTTP status the Worker answers a refused connect with; the body is a
/// [`ConnectionRefusalBody`].
pub const CONNECTION_REFUSAL_HTTP_STATUS: u16 = 429;

/// JSON body of a refused connect, so clients act on the reason, not the text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionRefusalBody {
    pub error: String,
    pub refusal_reason: ConnectionRefusalReason,
}

impl ConnectionRefusalBody {
    pub fn for_reason(refusal_reason: ConnectionRefusalReason) -> Self {
        let error = match refusal_reason {
            ConnectionRefusalReason::SessionMessageCapReached => "session message cap reached",
            ConnectionRefusalReason::PeerBindingCapReached => "session peer binding cap reached",
            ConnectionRefusalReason::SessionConnectionCapReached => "session connection cap reached",
        };
        Self { error: error.to_owned(), refusal_reason }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("refusal body serializes")
    }

    /// The reason in a refused connect's body; `None` for any other body.
    pub fn parse_reason(body: &str) -> Option<ConnectionRefusalReason> {
        serde_json::from_str::<Self>(body).ok().map(|parsed| parsed.refusal_reason)
    }
}

impl SessionUsageCounters {
    /// Admits and counts one inbound frame, or says which cap it breaks.
    /// Rejected frames are not counted, so the counters never pass the caps.
    pub fn try_admit_frame(
        &mut self,
        frame_length_bytes: u64,
        limits: &SessionRelayLimits,
    ) -> Result<(), FrameRejectionReason> {
        if frame_length_bytes > limits.maximum_frame_bytes {
            return Err(FrameRejectionReason::FrameLargerThanLimit);
        }
        if self.inbound_messages >= limits.maximum_inbound_messages_per_session {
            return Err(FrameRejectionReason::SessionMessageCapReached);
        }
        if self.inbound_bytes.saturating_add(frame_length_bytes)
            > limits.maximum_inbound_bytes_per_session
        {
            return Err(FrameRejectionReason::SessionByteCapReached);
        }
        self.inbound_messages += 1;
        self.inbound_bytes += frame_length_bytes;
        Ok(())
    }

    /// Admits and counts one authenticated connect. A connect is a billed
    /// request like a frame, so it spends one inbound message; one that binds
    /// a peer id for the first time also spends a peer binding.
    pub fn try_admit_connection(
        &mut self,
        binds_new_peer_id: bool,
        limits: &SessionRelayLimits,
    ) -> Result<(), ConnectionRefusalReason> {
        if self.inbound_messages >= limits.maximum_inbound_messages_per_session {
            return Err(ConnectionRefusalReason::SessionMessageCapReached);
        }
        if binds_new_peer_id && self.peer_bindings >= limits.maximum_peer_bindings_per_session {
            return Err(ConnectionRefusalReason::PeerBindingCapReached);
        }
        self.inbound_messages += 1;
        if binds_new_peer_id {
            self.peer_bindings += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: SessionRelayLimits = SessionRelayLimits {
        maximum_inbound_messages_per_session: 3,
        maximum_inbound_bytes_per_session: 100,
        maximum_frame_bytes: 60,
        maximum_connections_per_session: 4,
        maximum_peer_bindings_per_session: 2,
    };

    #[test]
    fn message_cap_stops_the_fourth_frame() {
        let mut counters = SessionUsageCounters::default();
        for _ in 0..3 {
            counters.try_admit_frame(10, &LIMITS).unwrap();
        }
        assert_eq!(
            counters.try_admit_frame(10, &LIMITS),
            Err(FrameRejectionReason::SessionMessageCapReached)
        );
        assert_eq!(counters.inbound_messages, 3);
    }

    #[test]
    fn byte_cap_and_frame_size_are_enforced_without_counting_rejects() {
        let mut counters = SessionUsageCounters::default();
        counters.try_admit_frame(60, &LIMITS).unwrap();
        assert_eq!(
            counters.try_admit_frame(61, &LIMITS),
            Err(FrameRejectionReason::FrameLargerThanLimit)
        );
        assert_eq!(
            counters.try_admit_frame(41, &LIMITS),
            Err(FrameRejectionReason::SessionByteCapReached)
        );
        counters.try_admit_frame(40, &LIMITS).unwrap();
        assert_eq!(counters.inbound_bytes, 100);
        assert_eq!(counters.inbound_messages, 2);
    }

    #[test]
    fn refusal_bodies_round_trip_and_only_lifetime_caps_are_final() {
        for reason in [
            ConnectionRefusalReason::SessionMessageCapReached,
            ConnectionRefusalReason::PeerBindingCapReached,
            ConnectionRefusalReason::SessionConnectionCapReached,
        ] {
            let body = ConnectionRefusalBody::for_reason(reason).to_json();
            assert_eq!(ConnectionRefusalBody::parse_reason(&body), Some(reason));
        }
        assert!(ConnectionRefusalReason::SessionMessageCapReached.is_lifetime_session_cap());
        assert!(ConnectionRefusalReason::PeerBindingCapReached.is_lifetime_session_cap());
        assert!(!ConnectionRefusalReason::SessionConnectionCapReached.is_lifetime_session_cap());
        assert_eq!(ConnectionRefusalBody::parse_reason("session message cap reached"), None);
    }

    #[test]
    fn connections_spend_messages_and_new_peer_ids_spend_bindings() {
        let mut counters = SessionUsageCounters::default();
        counters.try_admit_connection(true, &LIMITS).unwrap();
        counters.try_admit_connection(true, &LIMITS).unwrap();
        assert_eq!(
            counters.try_admit_connection(true, &LIMITS),
            Err(ConnectionRefusalReason::PeerBindingCapReached)
        );
        // A resume of an existing binding still fits until the message cap.
        counters.try_admit_connection(false, &LIMITS).unwrap();
        assert_eq!((counters.inbound_messages, counters.peer_bindings), (3, 2));
        assert_eq!(
            counters.try_admit_connection(false, &LIMITS),
            Err(ConnectionRefusalReason::SessionMessageCapReached)
        );
    }
}

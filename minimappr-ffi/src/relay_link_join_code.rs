//! The join-code half of `FieldRelayLink`: the host answers SPAKE2 flights
//! with its installed code's responder; a joiner runs one exchange per
//! attempt and installs the session key it obtains.

use minimappr_core::protocol::session_messages::JoinCodeKeyExchange;
use minimappr_core::protocol::wire_codes::KeyExchangeFlight;
use minimappr_core::protocol::SessionId;
use minimappr_core::session_crypto::SessionKey;
use minimappr_transport::join_code_exchange_over_relay::{
    HostRelayJoinCodeResponder, JoinerExchangeStep, JoinerRelayKeyExchange, RelayJoinExchangeError,
};
use minimappr_transport::{FieldJoinCode, RelayClientSession};
use rand_core::OsRng;

use crate::relay_link_types::FieldRelayLinkEvent;

pub(crate) struct InstalledHostJoinCode {
    pub lookup_code: String,
    pub responder: HostRelayJoinCodeResponder,
    pub exhaustion_reported: bool,
}

pub(crate) enum JoinerExchangePhase {
    /// Waiting for a welcomed socket with the host present.
    NotStarted,
    InFlight(JoinerRelayKeyExchange),
    SessionKeyObtained,
    /// Wrong or retired code: waits for `joiner_retry_join_code`.
    Rejected,
}

pub(crate) enum RelayLinkJoinCodeRole {
    Host { session_key: SessionKey, installed: Option<InstalledHostJoinCode>, maximum_failed_attempts: u32 },
    Joiner { join_code: FieldJoinCode, phase: JoinerExchangePhase },
}

/// The host's refusal when it has no live code: same shape the responder
/// sends, so the joiner reports `JoinCodeRejected` either way.
fn rejection_flight(session_id: SessionId, joiner_attempt_id: u32) -> JoinCodeKeyExchange {
    JoinCodeKeyExchange { session_id, joiner_attempt_id, flight: KeyExchangeFlight::Rejected, payload: Vec::new() }
}

impl RelayLinkJoinCodeRole {
    pub fn is_host(&self) -> bool {
        matches!(self, Self::Host { .. })
    }

    /// Host: answers one joiner flight; returns what the shell should know.
    pub fn host_answer_flight(
        &mut self,
        session: &mut RelayClientSession,
        session_id: SessionId,
        sender_peer_id: u32,
        flight: &JoinCodeKeyExchange,
    ) -> Vec<FieldRelayLinkEvent> {
        let Self::Host { session_key, installed, maximum_failed_attempts } = self else { return Vec::new() };
        let mut events = Vec::new();
        let reply_flight = match installed.as_mut() {
            None => rejection_flight(session_id, flight.joiner_attempt_id),
            Some(code) => {
                let failed_before = code.responder.failed_confirmations();
                let reply = code.responder.on_joiner_flight(sender_peer_id, flight, session_key, &mut OsRng);
                let failed_after = code.responder.failed_confirmations();
                if failed_after > failed_before {
                    events.push(FieldRelayLinkEvent::HostJoinAttemptFailed {
                        failed_attempts: failed_after,
                        maximum_failed_attempts: *maximum_failed_attempts,
                    });
                }
                if code.responder.is_exhausted() && !code.exhaustion_reported {
                    code.exhaustion_reported = true;
                    events.push(FieldRelayLinkEvent::HostJoinCodeExhausted);
                }
                if reply.joiner_received_session_key {
                    events.push(FieldRelayLinkEvent::HostAdmittedJoinerByCode { peer_id: sender_peer_id });
                }
                reply.reply_flight
            }
        };
        // A full control queue drops this reply: that attempt stalls until
        // the joiner's next reconnect restarts it (no guess is spent).
        let _ = session.send_key_exchange_flight(sender_peer_id, reply_flight);
        events
    }

    /// Joiner: starts an attempt when none is running and the host is
    /// reachable. A reconnect or the host (re)joining restarts an in-flight
    /// attempt (its flights may have died with a socket); only a wrong
    /// confirmation costs a guess.
    pub fn joiner_start_exchange(
        &mut self,
        session: &mut RelayClientSession,
        session_id: SessionId,
        host_peer_id: u32,
        restart_in_flight: bool,
    ) -> Vec<FieldRelayLinkEvent> {
        let Self::Joiner { join_code, phase } = self else { return Vec::new() };
        let startable = match phase {
            JoinerExchangePhase::NotStarted => true,
            JoinerExchangePhase::InFlight(_) => restart_in_flight,
            JoinerExchangePhase::SessionKeyObtained | JoinerExchangePhase::Rejected => false,
        };
        if !startable {
            return Vec::new();
        }
        // Flights of the attempt being replaced may still sit unwritten in
        // the queue (control frames outlive a socket); sent after the new
        // attempt's first flight they would cost the joiner a second guess.
        session.discard_queued_key_exchange_flights();
        let (exchange, first_flight) = JoinerRelayKeyExchange::start(join_code.secret_password_bytes(), session_id, &mut OsRng);
        if session.send_key_exchange_flight(host_peer_id, first_flight).is_err() {
            *phase = JoinerExchangePhase::NotStarted;
            return Vec::new();
        }
        *phase = JoinerExchangePhase::InFlight(exchange);
        vec![FieldRelayLinkEvent::JoinCodeExchangeStarted]
    }

    /// Joiner: advances the attempt with one host flight.
    pub fn joiner_on_host_flight(
        &mut self,
        session: &mut RelayClientSession,
        session_id: SessionId,
        host_peer_id: u32,
        flight: &JoinCodeKeyExchange,
    ) -> Vec<FieldRelayLinkEvent> {
        let Self::Joiner { phase, .. } = self else { return Vec::new() };
        let JoinerExchangePhase::InFlight(exchange) = phase else { return Vec::new() };
        match exchange.on_host_flight(flight) {
            Ok(JoinerExchangeStep::SendToHost(next_flight)) => {
                if session.send_key_exchange_flight(host_peer_id, next_flight).is_err() {
                    *phase = JoinerExchangePhase::NotStarted;
                }
                Vec::new()
            }
            Ok(JoinerExchangeStep::SessionKeyObtained(session_key)) => {
                session.install_session_key(&session_key, &session_id);
                *phase = JoinerExchangePhase::SessionKeyObtained;
                vec![FieldRelayLinkEvent::JoinCodeAccepted]
            }
            // A stale flight of an earlier attempt: this attempt goes on.
            Err(RelayJoinExchangeError::WrongAttempt | RelayJoinExchangeError::WrongSession) => Vec::new(),
            Err(_) => {
                *phase = JoinerExchangePhase::Rejected;
                vec![FieldRelayLinkEvent::JoinCodeRejected { remaining_attempts: None }]
            }
        }
    }

    /// Joiner: a corrected code; refused once the key is held.
    pub fn joiner_replace_code(&mut self, new_code: FieldJoinCode) -> bool {
        let Self::Joiner { join_code, phase } = self else { return false };
        if matches!(phase, JoinerExchangePhase::SessionKeyObtained) {
            return false;
        }
        *join_code = new_code;
        *phase = JoinerExchangePhase::NotStarted;
        true
    }
}

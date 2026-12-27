//! The joiner's side of the join code: from the relay's first word about the
//! host to the session key.
//!
//! The host's peer id is whatever the relay says: 1 for this page, a random
//! node id for the phone app. Two things keep another peer from passing for
//! the host. The relay gives the host role only to the holder of the session's
//! host token, and flights from any other peer are ignored here. And if the
//! relay itself lies, SPAKE2 still needs the code's secret digits, which the
//! relay never sees: without them nobody can seal a session key that opens.

use minimappr_core::protocol::session_messages::JoinCodeKeyExchange;
use minimappr_core::protocol::SessionId;
use minimappr_core::session_crypto::SessionKey;
use minimappr_relay_wire::RelayRole;
use minimappr_transport::join_code_exchange_over_relay::{JoinerExchangeStep, JoinerRelayKeyExchange, RelayJoinExchangeError};
use minimappr_transport::{FieldJoinCode, RelayClientEvent};
use rand_core::{CryptoRng, RngCore};

pub enum JoinerAction {
    Nothing,
    WaitForHost,
    /// A new attempt: earlier flights still queued are of no use.
    StartWithHost { host_peer_id: u32, flight: JoinCodeKeyExchange },
    SendToHost { host_peer_id: u32, flight: JoinCodeKeyExchange },
    InstallSessionKey(SessionKey),
    Fail(RelayJoinExchangeError),
}

pub struct JoinerKeyExchange {
    join_code: FieldJoinCode,
    session_id: SessionId,
    host_peer_id: Option<u32>,
    in_progress: Option<JoinerRelayKeyExchange>,
}

impl JoinerKeyExchange {
    pub fn new(join_code: FieldJoinCode, session_id: SessionId) -> Self {
        Self { join_code, session_id, host_peer_id: None, in_progress: None }
    }

    /// Not to be called once the session key is installed.
    pub fn on_relay_event(&mut self, event: &RelayClientEvent, random_source: &mut (impl RngCore + CryptoRng)) -> JoinerAction {
        match event {
            RelayClientEvent::Connected { host_peer_id: Some(host), .. }
            | RelayClientEvent::PeerJoined { peer_id: host, role: RelayRole::Host } => {
                let (started, flight) =
                    JoinerRelayKeyExchange::start(self.join_code.secret_password_bytes(), self.session_id, random_source);
                self.host_peer_id = Some(*host);
                self.in_progress = Some(started);
                JoinerAction::StartWithHost { host_peer_id: *host, flight }
            }
            RelayClientEvent::Connected { host_peer_id: None, .. } => self.lose_host(),
            RelayClientEvent::PeerLeft { peer_id } if self.host_peer_id == Some(*peer_id) => self.lose_host(),
            RelayClientEvent::Disconnected { .. } => {
                self.in_progress = None;
                JoinerAction::Nothing
            }
            RelayClientEvent::KeyExchangeFlightReceived { sender_peer_id, exchange } if self.host_peer_id == Some(*sender_peer_id) => {
                self.on_host_flight(*sender_peer_id, exchange)
            }
            _ => JoinerAction::Nothing,
        }
    }

    fn lose_host(&mut self) -> JoinerAction {
        self.host_peer_id = None;
        self.in_progress = None;
        JoinerAction::WaitForHost
    }

    fn on_host_flight(&mut self, host_peer_id: u32, flight: &JoinCodeKeyExchange) -> JoinerAction {
        let Some(exchange) = self.in_progress.as_mut() else { return JoinerAction::Nothing };
        match exchange.on_host_flight(flight) {
            Ok(JoinerExchangeStep::SendToHost(flight)) => JoinerAction::SendToHost { host_peer_id, flight },
            Ok(JoinerExchangeStep::SessionKeyObtained(key)) => {
                self.in_progress = None;
                JoinerAction::InstallSessionKey(key)
            }
            // A late answer to an attempt that a reconnect has replaced.
            Err(RelayJoinExchangeError::WrongAttempt | RelayJoinExchangeError::WrongSession) => JoinerAction::Nothing,
            Err(error) => JoinerAction::Fail(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minimappr_core::protocol::wire_codes::KeyExchangeFlight;
    use minimappr_transport::join_code_exchange_over_relay::HostRelayJoinCodeResponder;

    /// The phone app hosts under a random node id (`FieldSessionIdentity.newNodeId`).
    const PHONE_APP_HOST_PEER_ID: u32 = 0x1111_0001;
    const OTHER_PEER_ID: u32 = 0x9000_0002;
    const JOINER_PEER_ID: u32 = 0x9000_0003;
    const SESSION: SessionId = SessionId([7; 16]);
    const CODE: &str = "K7QX-731904";

    /// Deterministic, and only as random as these tests need.
    struct CountingRandomSource(u64);

    impl RngCore for CountingRandomSource {
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            self.0 ^ (self.0 >> 31)
        }
        fn fill_bytes(&mut self, bytes: &mut [u8]) {
            for byte in bytes {
                *byte = self.next_u64() as u8;
            }
        }
        fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), rand_core::Error> {
            self.fill_bytes(bytes);
            Ok(())
        }
    }

    impl CryptoRng for CountingRandomSource {}

    fn joiner() -> JoinerKeyExchange {
        JoinerKeyExchange::new(FieldJoinCode::parse(CODE).expect("a code"), SESSION)
    }

    fn host_with(code: &str) -> HostRelayJoinCodeResponder {
        HostRelayJoinCodeResponder::new(FieldJoinCode::parse(code).expect("a code").secret_password_bytes(), SESSION, 5, 4)
    }

    fn host_joined(peer_id: u32) -> RelayClientEvent {
        RelayClientEvent::PeerJoined { peer_id, role: RelayRole::Host }
    }

    fn flight_from(sender_peer_id: u32, exchange: &JoinCodeKeyExchange) -> RelayClientEvent {
        RelayClientEvent::KeyExchangeFlightReceived { sender_peer_id, exchange: exchange.clone() }
    }

    /// Host answers every flight until the joiner ends with a key or an error.
    fn run_exchange(joiner: &mut JoinerKeyExchange, host: &mut HostRelayJoinCodeResponder, key: &SessionKey) -> JoinerAction {
        let mut random = CountingRandomSource(3);
        let mut action = joiner.on_relay_event(&host_joined(PHONE_APP_HOST_PEER_ID), &mut random);
        loop {
            let (host_peer_id, flight) = match action {
                JoinerAction::StartWithHost { host_peer_id, flight } | JoinerAction::SendToHost { host_peer_id, flight } => (host_peer_id, flight),
                ended => return ended,
            };
            assert_eq!(host_peer_id, PHONE_APP_HOST_PEER_ID);
            let reply = host.on_joiner_flight(JOINER_PEER_ID, &flight, key, &mut random).reply_flight;
            // The same flight from anybody else changes nothing.
            assert!(matches!(joiner.on_relay_event(&flight_from(OTHER_PEER_ID, &reply), &mut random), JoinerAction::Nothing));
            action = joiner.on_relay_event(&flight_from(PHONE_APP_HOST_PEER_ID, &reply), &mut random);
        }
    }

    #[test]
    fn a_host_with_any_peer_id_gives_the_key_and_another_peer_cannot_interfere() {
        let key = SessionKey::generate(&mut CountingRandomSource(9));
        let outcome = run_exchange(&mut joiner(), &mut host_with(CODE), &key);
        assert!(matches!(outcome, JoinerAction::InstallSessionKey(_)));
    }

    /// A relay that calls the wrong peer "host" still cannot get a key accepted.
    #[test]
    fn a_peer_called_host_that_does_not_know_the_code_cannot_give_a_key() {
        let key = SessionKey::generate(&mut CountingRandomSource(9));
        let outcome = run_exchange(&mut joiner(), &mut host_with("K7QX-000000"), &key);
        assert!(matches!(outcome, JoinerAction::Fail(_)));

        // Nor when it skips the check of the joiner and makes a key up.
        let mut random = CountingRandomSource(5);
        let mut joiner = joiner();
        let JoinerAction::StartWithHost { flight, .. } = joiner.on_relay_event(&host_joined(PHONE_APP_HOST_PEER_ID), &mut random) else {
            panic!("no first flight")
        };
        let answer = host_with("K7QX-000000").on_joiner_flight(JOINER_PEER_ID, &flight, &key, &mut random).reply_flight;
        joiner.on_relay_event(&flight_from(PHONE_APP_HOST_PEER_ID, &answer), &mut random);
        let made_up = JoinCodeKeyExchange { flight: KeyExchangeFlight::SealedSessionKey, payload: vec![0x5A; 72], ..answer };
        let outcome = joiner.on_relay_event(&flight_from(PHONE_APP_HOST_PEER_ID, &made_up), &mut random);
        assert!(matches!(outcome, JoinerAction::Fail(_)));
    }

    #[test]
    fn only_the_hosts_leaving_ends_the_attempt_and_late_answers_to_an_old_one_are_ignored() {
        let key = SessionKey::generate(&mut CountingRandomSource(9));
        let mut random = CountingRandomSource(5);
        let mut joiner = joiner();
        let JoinerAction::StartWithHost { flight, .. } = joiner.on_relay_event(&host_joined(PHONE_APP_HOST_PEER_ID), &mut random) else {
            panic!("no first flight")
        };
        let old_answer = host_with(CODE).on_joiner_flight(JOINER_PEER_ID, &flight, &key, &mut random).reply_flight;
        let left = |peer_id| RelayClientEvent::PeerLeft { peer_id };
        assert!(matches!(joiner.on_relay_event(&left(OTHER_PEER_ID), &mut random), JoinerAction::Nothing));
        assert!(matches!(joiner.on_relay_event(&left(PHONE_APP_HOST_PEER_ID), &mut random), JoinerAction::WaitForHost));
        joiner.on_relay_event(&host_joined(PHONE_APP_HOST_PEER_ID), &mut random);
        let late = flight_from(PHONE_APP_HOST_PEER_ID, &old_answer);
        assert!(matches!(joiner.on_relay_event(&late, &mut random), JoinerAction::Nothing));
    }
}

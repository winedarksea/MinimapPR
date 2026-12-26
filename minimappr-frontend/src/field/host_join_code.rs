//! The host's side of its join code: answers joiners, notices when wrong
//! tries have used the code up, and replaces it when the person asks.

use std::cell::RefCell;

use leptos::prelude::{GetUntracked, Set, Update};
use minimappr_core::protocol::session_messages::JoinCodeKeyExchange;
use minimappr_core::protocol::SessionId;
use minimappr_core::session_crypto::{SessionKey, DEFAULT_MAXIMUM_FAILED_CONFIRMATIONS};
use minimappr_transport::join_code_exchange_over_relay::HostRelayJoinCodeResponder;
use minimappr_transport::web_websocket::{BrowserCryptoRandomSource, RelayFetchClient, WebRelayError};
use minimappr_transport::{FieldJoinCode, RelayTransportConfig};

use super::field_configuration::RELAY_HTTP_BASE_URL;
use super::field_signals::FieldSignals;
use super::join_code_state::JoinCodeState;

/// The relay's answer for a code it no longer has.
const HTTP_NOT_FOUND: u16 = 404;

struct CurrentCode {
    code: FieldJoinCode,
    responder: HostRelayJoinCodeResponder,
}

pub struct HostJoinCode {
    session_id: SessionId,
    session_key: SessionKey,
    relay_session_name: String,
    host_token: String,
    current: RefCell<CurrentCode>,
}

fn new_code(lookup_code: String, session_id: SessionId, random_source: &mut BrowserCryptoRandomSource) -> CurrentCode {
    let code = FieldJoinCode::with_generated_secret(lookup_code, random_source);
    let responder = HostRelayJoinCodeResponder::new(
        code.secret_password_bytes(),
        session_id,
        DEFAULT_MAXIMUM_FAILED_CONFIRMATIONS,
        RelayTransportConfig::default().maximum_pending_join_code_exchanges,
    );
    CurrentCode { code, responder }
}

impl HostJoinCode {
    pub fn new(
        lookup_code: String,
        session_id: SessionId,
        session_key: SessionKey,
        relay_session_name: String,
        host_token: String,
        random_source: &mut BrowserCryptoRandomSource,
    ) -> Self {
        let current = RefCell::new(new_code(lookup_code, session_id, random_source));
        Self { session_id, session_key, relay_session_name, host_token, current }
    }

    pub fn show(&self, signals: FieldSignals) {
        let current = self.current.borrow();
        // A reconnect must not bring a used-up code back.
        if !current.responder.is_exhausted() {
            signals.join_code.set(JoinCodeState::Usable(current.code.display_text()));
        }
    }

    pub fn answer_joiner(
        &self,
        sender_peer_id: u32,
        exchange: &JoinCodeKeyExchange,
        random_source: &mut BrowserCryptoRandomSource,
        signals: FieldSignals,
    ) -> JoinCodeKeyExchange {
        let mut current = self.current.borrow_mut();
        let reply = current.responder.on_joiner_flight(sender_peer_id, exchange, &self.session_key, random_source);
        if let Some(failure) = &reply.failure {
            signals.log_relay(format!("join attempt from {sender_peer_id} refused: {failure:?}"));
        }
        if reply.joiner_received_session_key {
            signals.group_members.update(|members| members.on_peer_received_session_key(sender_peer_id));
            signals.log_relay(format!("peer {sender_peer_id} joined by code (session key sent sealed)"));
        }
        if current.responder.is_exhausted() && signals.join_code.get_untracked().usable_code().is_some() {
            signals.join_code.set(JoinCodeState::UsedUp { renewing: false, renewal_failure: None });
        }
        reply.reply_flight
    }

    /// The old lookup goes first: while the relay still resolved it, whoever
    /// guessed at the old code could use up the new one too.
    pub async fn replace(&self, random_source: &mut BrowserCryptoRandomSource) -> Result<(), WebRelayError> {
        let relay = RelayFetchClient::new(RELAY_HTTP_BASE_URL);
        let old_lookup_code = self.current.borrow().code.lookup_code.clone();
        match relay.revoke_join_code(&old_lookup_code, &self.host_token).await {
            Ok(()) | Err(WebRelayError::Status { status_code: HTTP_NOT_FOUND, .. }) => {}
            Err(error) => return Err(error),
        }
        let issued = relay.issue_join_code(&self.relay_session_name, &self.host_token).await?;
        *self.current.borrow_mut() = new_code(issued.lookup_code, self.session_id, random_source);
        Ok(())
    }
}

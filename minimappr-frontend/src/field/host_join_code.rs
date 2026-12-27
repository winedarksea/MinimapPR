//! The host's side of its join code: answers joiners, notices when the code
//! has run out or wrong tries have used it up, and replaces it when the person asks.

use std::cell::RefCell;

use leptos::prelude::{Set, Update, WithUntracked};
use minimappr_core::protocol::session_messages::JoinCodeKeyExchange;
use minimappr_core::protocol::SessionId;
use minimappr_core::session_crypto::{SessionKey, DEFAULT_MAXIMUM_FAILED_CONFIRMATIONS};
use minimappr_relay_wire::relay_http_api::IssuedJoinCodeLookup;
use minimappr_transport::join_code_exchange_over_relay::HostRelayJoinCodeResponder;
use minimappr_transport::web_websocket::{BrowserCryptoRandomSource, RelayFetchClient, WebRelayError};
use minimappr_transport::{FieldJoinCode, RelayTransportConfig};

use super::field_configuration::RELAY_HTTP_BASE_URL;
use super::field_signals::FieldSignals;
use super::join_code_state::{JoinCodeEnd, JoinCodeState};

/// The relay's answer for a code it no longer has.
const HTTP_NOT_FOUND: u16 = 404;

struct CurrentCode {
    code: FieldJoinCode,
    responder: HostRelayJoinCodeResponder,
    /// `None` when this phone's clock cannot be right.
    expires_at_unix_milliseconds: Option<f64>,
}

impl CurrentCode {
    fn end(&self) -> Option<JoinCodeEnd> {
        if self.responder.is_exhausted() {
            Some(JoinCodeEnd::TooManyWrongTries)
        } else if self.expires_at_unix_milliseconds.is_some_and(|expires_at| js_sys::Date::now() >= expires_at) {
            Some(JoinCodeEnd::RanOut)
        } else {
            None
        }
    }
}

pub struct HostJoinCode {
    session_id: SessionId,
    session_key: SessionKey,
    relay_session_name: String,
    host_token: String,
    current: RefCell<CurrentCode>,
}

fn new_code(issued: IssuedJoinCodeLookup, session_id: SessionId, random_source: &mut BrowserCryptoRandomSource) -> CurrentCode {
    let code = FieldJoinCode::with_generated_secret(issued.lookup_code, random_source);
    let responder = HostRelayJoinCodeResponder::new(
        code.secret_password_bytes(),
        session_id,
        DEFAULT_MAXIMUM_FAILED_CONFIRMATIONS,
        RelayTransportConfig::default().maximum_pending_join_code_exchanges,
    );
    // A clock that calls a fresh code old cannot tell when it runs out.
    let expires_at = issued.expires_at_unix_ms as f64;
    let expires_at_unix_milliseconds = (expires_at > js_sys::Date::now()).then_some(expires_at);
    CurrentCode { code, responder, expires_at_unix_milliseconds }
}

impl HostJoinCode {
    pub fn new(
        issued: IssuedJoinCodeLookup,
        session_id: SessionId,
        session_key: SessionKey,
        relay_session_name: String,
        host_token: String,
        random_source: &mut BrowserCryptoRandomSource,
    ) -> Self {
        let current = RefCell::new(new_code(issued, session_id, random_source));
        Self { session_id, session_key, relay_session_name, host_token, current }
    }

    pub fn show(&self, signals: FieldSignals) {
        let current = self.current.borrow();
        // A reconnect must not bring an ended code back.
        if current.end().is_none() {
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
        drop(current);
        self.withdraw_if_ended(signals);
        reply.reply_flight
    }

    /// Takes the code off the page once nobody can join with it any more.
    pub fn withdraw_if_ended(&self, signals: FieldSignals) {
        let is_shown = signals.join_code.with_untracked(|code| code.usable_code().is_some());
        if let (true, Some(end)) = (is_shown, self.current.borrow().end()) {
            signals.join_code.set(JoinCodeState::Ended { end, renewing: false, renewal_failure: None });
        }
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
        *self.current.borrow_mut() = new_code(issued, self.session_id, random_source);
        Ok(())
    }
}

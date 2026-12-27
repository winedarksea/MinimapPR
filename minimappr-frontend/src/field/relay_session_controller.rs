//! Host / join-by-code flows over the relay, driven from the browser.
//!
//! Host: register a relayed session, pair the Worker's lookup code with a
//! locally minted secret (never sent to the relay), answer SPAKE2 flights.
//! Joiner: resolve the lookup half, run SPAKE2 through the relay, install
//! the session key, then exchange sealed `FieldMessage`s.
//! All of it is `minimappr-transport` + `minimappr-core` compiled to wasm.
//!
//! Each try to enter a session is one numbered attempt. Leaving, failing or
//! trying again ends it, and whatever still arrives for it is ignored.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gloo_timers::callback::Interval;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::{GetUntracked, Set, Update};
use minimappr_core::protocol::{FieldMessage, NodeId, SessionId};
use minimappr_core::session_crypto::SessionKey;
use minimappr_relay_wire::relay_http_api::{decode_hex, encode_hex, CreateRelaySessionRequest};
use minimappr_relay_wire::{RelayRole, BROADCAST_PEER_ID};
use minimappr_transport::join_code_exchange_over_relay::{
    random_provisional_joiner_peer_id, JoinerExchangeStep, JoinerRelayKeyExchange, RelayJoinExchangeError,
};
use minimappr_transport::web_websocket::{
    BrowserCryptoRandomSource, RelayFetchClient, WebRelayDriver, WebRelayDriverOptions, WebRelayError,
};
use minimappr_transport::{FieldJoinCode, RelayClientEvent, RelayClientSession, RelayTransportConfig};
use wasm_bindgen_futures::spawn_local;

use super::field_configuration::{
    HOST_RELAY_PEER_ID, RELAY_HTTP_BASE_URL, RELAY_TICK_INTERVAL_MILLISECONDS, SESSION_ENTRY_TIMEOUT_MILLISECONDS,
};
use super::field_signals::FieldSignals;
use super::group_coverage::GroupMembers;
use super::host_join_code::HostJoinCode;
use super::join_code_state::JoinCodeState;
use super::relay_message_receiver::{receive_peer_message, UnreadableMessageLog};
use super::session_phase::{SessionEntryFailure, SessionEntryStep, SessionPhase, SessionRole};
use crate::mock::field_shim;
use crate::state::AppState;

const SESSION_ID_LENGTH_BYTES: usize = 16;

struct ActiveRelay {
    driver: WebRelayDriver,
    _tick_timer: Interval,
    is_host: bool,
    /// Host only.
    join_code: Option<Rc<HostJoinCode>>,
}

thread_local! {
    static ACTIVE_RELAY: RefCell<Option<ActiveRelay>> = const { RefCell::new(None) };
    static CURRENT_ATTEMPT_NUMBER: Cell<u64> = const { Cell::new(0) };
}

/// One attempt with what it reports to.
#[derive(Clone)]
struct SessionAttempt {
    number: u64,
    role: SessionRole,
    signals: FieldSignals,
    app_state: AppState,
}

impl SessionAttempt {
    /// `None` while another attempt runs or a session is open.
    fn begin(role: SessionRole, signals: FieldSignals, app_state: AppState) -> Option<Self> {
        if !signals.session_phase.get_untracked().may_enter() {
            return None;
        }
        close_active_relay();
        let attempt = Self { number: next_attempt_number(), role, signals, app_state };
        signals.group_members.set(GroupMembers::default());
        signals.join_code.set(JoinCodeState::None);
        attempt.set_step(SessionEntryStep::AskingRelay);
        let timed_attempt = attempt.clone();
        spawn_local(async move {
            TimeoutFuture::new(SESSION_ENTRY_TIMEOUT_MILLISECONDS).await;
            if let (true, SessionPhase::Entering { step, .. }) =
                (timed_attempt.is_current(), timed_attempt.signals.session_phase.get_untracked())
            {
                timed_attempt.fail(SessionEntryFailure::TimedOut(step));
            }
        });
        Some(attempt)
    }

    fn is_current(&self) -> bool {
        CURRENT_ATTEMPT_NUMBER.with(Cell::get) == self.number
    }

    fn set_step(&self, step: SessionEntryStep) {
        set_session_phase(SessionPhase::Entering { role: self.role, step }, self.signals, &self.app_state);
    }

    fn set_in_session(&self, peer_id: u32, relay_connected: bool) {
        let phase = SessionPhase::InSession { role: self.role, peer_id, relay_connected };
        set_session_phase(phase, self.signals, &self.app_state);
    }

    fn fail(&self, failure: SessionEntryFailure) {
        if !self.is_current() {
            return;
        }
        next_attempt_number();
        close_active_relay();
        let what = if self.role == SessionRole::Host { "session start failed" } else { "join failed" };
        self.signals.log_relay(format!("{what}: {}", failure.text()));
        self.signals.join_code.set(JoinCodeState::None);
        set_session_phase(SessionPhase::Failed { role: self.role, failure }, self.signals, &self.app_state);
    }
}

fn next_attempt_number() -> u64 {
    CURRENT_ATTEMPT_NUMBER.with(|number| {
        number.set(number.get() + 1);
        number.get()
    })
}

fn set_session_phase(phase: SessionPhase, signals: FieldSignals, app_state: &AppState) {
    signals.session_phase.set(phase);
    field_shim::publish_relay_connection(app_state, phase.relay_connected(), phase.relay_reconnecting());
}

/// Back to solo, from a session, a failed attempt or one still running.
pub fn leave_session(signals: FieldSignals, app_state: &AppState) {
    next_attempt_number();
    close_active_relay();
    signals.join_code.set(JoinCodeState::None);
    signals.group_members.set(GroupMembers::default());
    set_session_phase(SessionPhase::Solo, signals, app_state);
}

fn close_active_relay() {
    let Some(relay) = ACTIVE_RELAY.with(|slot| slot.borrow_mut().take()) else { return };
    relay.driver.shut_down();
    // This may run inside the relay's own timer callback, which must not be
    // freed while it runs.
    spawn_local(async move { drop(relay) });
}

fn random_source() -> Result<BrowserCryptoRandomSource, SessionEntryFailure> {
    BrowserCryptoRandomSource::from_global().ok_or(SessionEntryFailure::BrowserHasNoWebCrypto)
}

/// Sender sequences must exceed anything this peer id sent before in the
/// session (receivers' replay windows); wall-clock milliseconds survive a
/// page reload, the case relay.md flags as open for shells.
fn initial_sender_sequence() -> u64 {
    js_sys::Date::now() as u64
}

/// Keeps only what is safe to show; see `SessionEntryFailure`.
fn entry_failure(role: SessionRole, error: WebRelayError) -> SessionEntryFailure {
    match error {
        WebRelayError::Status { status_code, .. } => SessionEntryFailure::from_relay_status(role, status_code),
        WebRelayError::Http(_) | WebRelayError::WebSocket(_) | WebRelayError::Transport(_) => SessionEntryFailure::RelayUnreachable,
    }
}

fn open_relay(driver: WebRelayDriver, attempt: &SessionAttempt, join_code: Option<Rc<HostJoinCode>>) -> Result<(), SessionEntryFailure> {
    let ticking_driver = driver.clone();
    let mut unreadable_messages = UnreadableMessageLog::default();
    let signals = attempt.signals;
    let tick_timer = Interval::new(RELAY_TICK_INTERVAL_MILLISECONDS, move || {
        ticking_driver.tick();
        let statistics = ticking_driver.with_session(|session, _now| session.inbound_statistics());
        if let Some(line) = unreadable_messages.line_for_new(&statistics) {
            signals.log_relay(line);
        }
    });
    let is_host = attempt.role == SessionRole::Host;
    let connecting_driver = driver.clone();
    ACTIVE_RELAY.with(|slot| *slot.borrow_mut() = Some(ActiveRelay { driver, _tick_timer: tick_timer, is_host, join_code }));
    attempt.set_step(SessionEntryStep::OpeningConnection);
    connecting_driver.connect().map_err(|error| entry_failure(attempt.role, error))
}

/// Events every role handles the same way.
fn handle_common_event(event: &RelayClientEvent, attempt: &SessionAttempt) {
    let signals = attempt.signals;
    match event {
        RelayClientEvent::Connected { peer_id, host_peer_id, connected_peer_ids, .. } => {
            signals.group_members.update(|members| members.on_connected(connected_peer_ids, *host_peer_id));
            if signals.session_phase.get_untracked().session_key_installed() {
                attempt.set_in_session(*peer_id, true);
            }
        }
        RelayClientEvent::Disconnected { .. } => match signals.session_phase.get_untracked() {
            SessionPhase::InSession { peer_id, .. } => attempt.set_in_session(peer_id, false),
            _ => attempt.set_step(SessionEntryStep::OpeningConnection),
        },
        RelayClientEvent::PeerJoined { peer_id, role } => {
            signals.group_members.update(|members| members.on_peer_joined(*peer_id, *role == RelayRole::Host));
            signals.log_relay(format!("peer {peer_id} connected to the relay ({role:?})"));
        }
        RelayClientEvent::PeerLeft { peer_id } => {
            signals.group_members.update(|members| members.on_peer_left(*peer_id));
            signals.log_relay(format!("peer {peer_id} left"));
        }
        RelayClientEvent::MessageReceived { sender, message } => receive_peer_message(sender.0, message, signals, &attempt.app_state),
        RelayClientEvent::UnknownMessageKindReceived { sender, message_kind_id } => {
            signals.log_relay(format!("sealed from {}: unknown kind {message_kind_id}", sender.0));
        }
        RelayClientEvent::FrameRejectedByRelay { reason, .. } => signals.log_relay(format!("relay rejected a frame: {reason:?}")),
        RelayClientEvent::KeyExchangeFlightReceived { .. } => {}
        // Phone-app tunnel lane only; the PWA uses the field-message lane.
        RelayClientEvent::TunnelledEnvelopeReceived { .. } => {}
    }
}

pub async fn host_new_session(signals: FieldSignals, app_state: AppState) {
    let Some(attempt) = SessionAttempt::begin(SessionRole::Host, signals, app_state) else { return };
    if let Err(failure) = open_hosted_session(&attempt).await {
        attempt.fail(failure);
    }
}

async fn open_hosted_session(attempt: &SessionAttempt) -> Result<(), SessionEntryFailure> {
    let mut rng = random_source()?;
    let mut session_id_bytes = [0_u8; SESSION_ID_LENGTH_BYTES];
    rand_core::RngCore::fill_bytes(&mut rng, &mut session_id_bytes);
    let session_id = SessionId(session_id_bytes);
    let session_key = SessionKey::generate(&mut rng);
    let created = RelayFetchClient::new(RELAY_HTTP_BASE_URL)
        .create_session(&CreateRelaySessionRequest {
            field_session_id_hex: encode_hex(&session_id.0),
            issue_join_code: true,
        })
        .await
        .map_err(|error| entry_failure(SessionRole::Host, error))?;
    if !attempt.is_current() {
        return Ok(());
    }
    let lookup = created.join_code.ok_or(SessionEntryFailure::RelayAnswerNotUnderstood)?;
    let join_code = Rc::new(HostJoinCode::new(
        lookup.lookup_code,
        session_id,
        session_key.clone(),
        created.relay_session_name.clone(),
        created.host_token.clone(),
        &mut rng,
    ));
    let session = RelayClientSession::new(
        RelayTransportConfig::default(),
        HOST_RELAY_PEER_ID,
        Some((&session_key, &session_id)),
        initial_sender_sequence(),
    );
    let driver = WebRelayDriver::new(
        session,
        RELAY_HTTP_BASE_URL,
        &created.relay_session_name,
        &created.host_token,
        WebRelayDriverOptions::default(),
    )
    .map_err(|error| entry_failure(SessionRole::Host, error))?;
    let sink_driver = driver.clone();
    let sink_attempt = attempt.clone();
    let sink_join_code = join_code.clone();
    driver.set_event_sink(move |event| {
        if !sink_attempt.is_current() {
            return;
        }
        let signals = sink_attempt.signals;
        match &event {
            // The host made the key itself; the session is open once the relay is.
            RelayClientEvent::Connected { peer_id, .. } => {
                sink_join_code.show(signals);
                sink_attempt.set_in_session(*peer_id, true);
            }
            RelayClientEvent::KeyExchangeFlightReceived { sender_peer_id, exchange } => {
                let reply_flight = sink_join_code.answer_joiner(*sender_peer_id, exchange, &mut rng, signals);
                send_key_exchange_flight(&sink_driver, *sender_peer_id, reply_flight, signals);
            }
            _ => {}
        }
        handle_common_event(&event, &sink_attempt);
    });
    open_relay(driver, attempt, Some(join_code))
}

/// Replaces a used-up code. The session and everyone in it stay.
pub async fn renew_join_code(signals: FieldSignals) {
    let Some(join_code) = ACTIVE_RELAY.with(|slot| slot.borrow().as_ref().and_then(|active| active.join_code.clone())) else {
        return;
    };
    if !matches!(signals.join_code.get_untracked(), JoinCodeState::UsedUp { renewing: false, .. }) {
        return;
    }
    let attempt_number = CURRENT_ATTEMPT_NUMBER.with(Cell::get);
    signals.join_code.set(JoinCodeState::UsedUp { renewing: true, renewal_failure: None });
    let outcome = match random_source() {
        Ok(mut rng) => join_code.replace(&mut rng).await.map_err(|error| entry_failure(SessionRole::Host, error)),
        Err(failure) => Err(failure),
    };
    // The person may have left the session meanwhile.
    if CURRENT_ATTEMPT_NUMBER.with(Cell::get) != attempt_number {
        return;
    }
    match outcome {
        Ok(()) => join_code.show(signals),
        Err(failure) => signals.join_code.set(JoinCodeState::UsedUp { renewing: false, renewal_failure: Some(failure) }),
    }
}

pub async fn join_session_by_code(typed_code: String, signals: FieldSignals, app_state: AppState) {
    let Some(attempt) = SessionAttempt::begin(SessionRole::Joiner, signals, app_state) else { return };
    if let Err(failure) = open_joined_session(&typed_code, &attempt).await {
        attempt.fail(failure);
    }
}

async fn open_joined_session(typed_code: &str, attempt: &SessionAttempt) -> Result<(), SessionEntryFailure> {
    let join_code = FieldJoinCode::parse(typed_code).map_err(|_| SessionEntryFailure::NotAJoinCode)?;
    let mut rng = random_source()?;
    let resolved = RelayFetchClient::new(RELAY_HTTP_BASE_URL)
        .resolve_join_code(&join_code.lookup_code, RelayRole::Node)
        .await
        .map_err(|error| entry_failure(SessionRole::Joiner, error))?;
    if !attempt.is_current() {
        return Ok(());
    }
    let session_id_bytes: [u8; SESSION_ID_LENGTH_BYTES] = decode_hex(&resolved.field_session_id_hex)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(SessionEntryFailure::RelayAnswerNotUnderstood)?;
    let session_id = SessionId(session_id_bytes);
    let provisional_peer_id = random_provisional_joiner_peer_id(&mut rng);

    let session = RelayClientSession::new(RelayTransportConfig::default(), provisional_peer_id, None, initial_sender_sequence());
    let driver = WebRelayDriver::new(
        session,
        RELAY_HTTP_BASE_URL,
        &resolved.relay_session_name,
        &resolved.role_token,
        WebRelayDriverOptions::default(),
    )
    .map_err(|error| entry_failure(SessionRole::Joiner, error))?;
    let sink_driver = driver.clone();
    let sink_attempt = attempt.clone();
    let mut exchange: Option<JoinerRelayKeyExchange> = None;
    driver.set_event_sink(move |event| {
        if !sink_attempt.is_current() {
            return;
        }
        let signals = sink_attempt.signals;
        handle_common_event(&event, &sink_attempt);
        if signals.session_phase.get_untracked().session_key_installed() {
            return;
        }
        match &event {
            RelayClientEvent::Connected { host_peer_id: Some(host), .. }
            | RelayClientEvent::PeerJoined { peer_id: host, role: RelayRole::Host } => {
                let (started, first_flight) = JoinerRelayKeyExchange::start(join_code.secret_password_bytes(), session_id, &mut rng);
                exchange = Some(started);
                sink_attempt.set_step(SessionEntryStep::CheckingCode);
                send_key_exchange_flight(&sink_driver, *host, first_flight, signals);
                signals.log_relay("sent SPAKE2 flight 1 to host".to_string());
            }
            RelayClientEvent::Connected { host_peer_id: None, .. } | RelayClientEvent::PeerLeft { peer_id: HOST_RELAY_PEER_ID } => {
                exchange = None;
                sink_attempt.set_step(SessionEntryStep::WaitingForHost);
            }
            RelayClientEvent::Disconnected { .. } => exchange = None,
            // Only the host's: another peer's flight must not end this attempt.
            RelayClientEvent::KeyExchangeFlightReceived { sender_peer_id: HOST_RELAY_PEER_ID, exchange: flight } => {
                let Some(in_progress) = exchange.as_mut() else { return };
                match in_progress.on_host_flight(flight) {
                    Ok(JoinerExchangeStep::SendToHost(next)) => send_key_exchange_flight(&sink_driver, HOST_RELAY_PEER_ID, next, signals),
                    Ok(JoinerExchangeStep::SessionKeyObtained(key)) => {
                        exchange = None;
                        sink_driver.with_session(|session, _now| session.install_session_key(&key, &session_id));
                        sink_attempt.set_in_session(provisional_peer_id, true);
                        signals.log_relay("join code accepted; session key installed".to_string());
                    }
                    Err(RelayJoinExchangeError::RejectedByHost) => sink_attempt.fail(SessionEntryFailure::CodeRefusedByHost),
                    Err(error) => {
                        signals.log_relay(format!("key exchange error: {error:?}"));
                        sink_attempt.fail(SessionEntryFailure::CodeCheckFailed);
                    }
                }
            }
            _ => {}
        }
    });
    open_relay(driver, attempt, None)
}

/// A lost flight ends in the entry timeout; the log says why.
fn send_key_exchange_flight(
    driver: &WebRelayDriver,
    recipient_peer_id: u32,
    flight: minimappr_core::protocol::session_messages::JoinCodeKeyExchange,
    signals: FieldSignals,
) {
    if let Err(error) = driver.with_session(|session, _now| session.send_key_exchange_flight(recipient_peer_id, flight)) {
        signals.log_relay(format!("key exchange not sent: {error}"));
    }
}

/// The driver is cloned out first: sending can dispatch events, and those may
/// close the relay.
fn active_driver() -> Option<(WebRelayDriver, bool)> {
    ACTIVE_RELAY.with(|slot| slot.borrow().as_ref().map(|active| (active.driver.clone(), active.is_host)))
}

/// Sends a sealed message: joiners to the host, the host to everyone.
pub fn send_sealed_message(message: &FieldMessage) -> Result<(), String> {
    let (driver, is_host) = active_driver().ok_or("no relay session")?;
    let recipient = if is_host { NodeId(BROADCAST_PEER_ID) } else { NodeId(HOST_RELAY_PEER_ID) };
    driver
        .with_session(|session, _now| session.send_message(recipient, message))
        .map_err(|error| error.to_string())
}

/// This phone's relay peer id, used as the sender `NodeId` in messages.
pub fn local_peer_id() -> Option<u32> {
    active_driver().map(|(driver, _is_host)| driver.with_session(|session, _now| session.local_peer_id()))
}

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
use leptos::prelude::{GetUntracked, Set, Update, WithUntracked};
use minimappr_core::protocol::{FieldMessage, NodeId, SessionId};
use minimappr_core::session_crypto::SessionKey;
use minimappr_relay_wire::relay_http_api::{decode_hex, encode_hex, CreateRelaySessionRequest};
use minimappr_relay_wire::{RelayRole, BROADCAST_PEER_ID};
use minimappr_transport::join_code_exchange_over_relay::{random_provisional_joiner_peer_id, RelayJoinExchangeError};
use minimappr_transport::web_websocket::{
    RelayFetchClient, WebRelayDriver, WebRelayDriverOptions, WebRelayError,
};
use minimappr_transport::{FieldJoinCode, RelayClientEvent, RelayClientSession, RelayTransportConfig};
use wasm_bindgen_futures::spawn_local;

use super::capture_controller::device_sample_index_now;
use super::field_configuration::{
    HOST_RELAY_PEER_ID, RELAY_HTTP_BASE_URL, RELAY_TICK_INTERVAL_MILLISECONDS, SESSION_ENTRY_TIMEOUT_MILLISECONDS,
};
use super::field_message_builders::build_heartbeat;
use super::field_signals::FieldSignals;
use super::group_coverage::{GroupMembers, PeerProgram};
use super::host_join_code::HostJoinCode;
use super::join_code_state::JoinCodeState;
use super::joiner_key_exchange::{JoinerAction, JoinerKeyExchange};
use super::page_announcement::HostAnnouncements;
use super::relay_entry_support::{entry_failure, initial_sender_sequence, random_source};
use super::relay_message_receiver::{receive_peer_message, UnreadableMessageLog};
use super::session_notice::UnsentSounds;
use super::sounds_underway::SoundsUnderway;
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
    sounds_underway: Rc<RefCell<SoundsUnderway>>,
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
    sounds_underway: Rc<RefCell<SoundsUnderway>>,
}

impl SessionAttempt {
    /// `None` while another attempt runs or a session is open.
    fn begin(role: SessionRole, signals: FieldSignals, app_state: AppState) -> Option<Self> {
        if !signals.session_phase.get_untracked().may_enter() {
            return None;
        }
        close_active_relay();
        let attempt = Self { number: next_attempt_number(), role, signals, app_state, sounds_underway: Rc::default() };
        signals.group_members.set(GroupMembers::default());
        signals.join_code.set(JoinCodeState::None);
        signals.unsent_sounds.set(UnsentSounds::default());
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
    signals.unsent_sounds.set(UnsentSounds::default());
    set_session_phase(SessionPhase::Solo, signals, app_state);
}

fn close_active_relay() {
    let Some(relay) = ACTIVE_RELAY.with(|slot| slot.borrow_mut().take()) else { return };
    relay.driver.shut_down();
    // This may run inside the relay's own timer callback, which must not be
    // freed while it runs.
    spawn_local(async move { drop(relay) });
}

fn open_relay(driver: WebRelayDriver, attempt: &SessionAttempt, join_code: Option<Rc<HostJoinCode>>) -> Result<(), SessionEntryFailure> {
    let ticking_driver = driver.clone();
    let mut unreadable_messages = UnreadableMessageLog::default();
    let ticking_join_code = join_code.clone();
    let ticking_sounds = attempt.sounds_underway.clone();
    let mut host_announcements = HostAnnouncements::default();
    let signals = attempt.signals;
    let tick_timer = Interval::new(RELAY_TICK_INTERVAL_MILLISECONDS, move || {
        ticking_driver.tick();
        let statistics = ticking_driver.with_session(|session, _now| session.inbound_statistics());
        if let Some(line) = unreadable_messages.line_for_new(&statistics) {
            signals.log_relay(line);
        }
        announce_to_silent_host(&mut host_announcements, signals);
        if let Some(join_code) = &ticking_join_code {
            join_code.withdraw_if_ended(signals);
        }
        let relay_connected = signals.session_phase.get_untracked().relay_connected();
        if relay_connected && ticking_sounds.borrow_mut().take_passed(js_sys::Date::now()) {
            signals.unsent_sounds.update(|unsent| unsent.relay_dropped_a_sound = false);
        }
    });
    let is_host = attempt.role == SessionRole::Host;
    let sounds_underway = attempt.sounds_underway.clone();
    let connecting_driver = driver.clone();
    ACTIVE_RELAY.with(|slot| *slot.borrow_mut() = Some(ActiveRelay { driver, _tick_timer: tick_timer, is_host, join_code, sounds_underway }));
    attempt.set_step(SessionEntryStep::OpeningConnection);
    connecting_driver.connect().map_err(|error| entry_failure(attempt.role, error))
}

/// Events every role handles the same way.
fn handle_common_event(event: &RelayClientEvent, attempt: &SessionAttempt) {
    let signals = attempt.signals;
    match event {
        RelayClientEvent::Connected { peer_id, host_peer_id, connected_peer_ids, .. } => {
            attempt.sounds_underway.borrow_mut().on_connected(js_sys::Date::now());
            signals.group_members.update(|members| members.on_connected(connected_peer_ids.as_deref().unwrap_or_default(), *host_peer_id));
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
        RelayClientEvent::MessageReceived { sender, message } => {
            let is_new = note_peer_program(sender.0, PeerProgram::ThisPage, signals);
            // A joiner that announces itself again did not get the first answer.
            let asks = is_new || matches!(message, FieldMessage::Heartbeat(_));
            if asks && attempt.role == SessionRole::Host {
                announce_this_page(sender.0, signals);
            }
            receive_peer_message(sender.0, message, signals, &attempt.app_state);
        }
        RelayClientEvent::UnknownMessageKindReceived { sender, message_kind_id } => {
            signals.log_relay(format!("sealed from {}: unknown kind {message_kind_id}", sender.0));
        }
        RelayClientEvent::FrameRejectedByRelay { reason, recipient_peer_id } => {
            signals.log_relay(format!("relay rejected a frame: {reason:?}"));
            if attempt.sounds_underway.borrow_mut().on_refused(*recipient_peer_id) {
                signals.unsent_sounds.update(|unsent| unsent.relay_dropped_a_sound = true);
            }
        }
        // The second is for the phone app's lane only.
        RelayClientEvent::KeyExchangeFlightReceived { .. } | RelayClientEvent::FieldMessagePeerHeard { .. } => {}
        // Its content is for other phone apps; that it came says who sent it.
        RelayClientEvent::TunnelledEnvelopeReceived { sender, .. } => {
            if note_peer_program(sender.0, PeerProgram::PhoneApp, signals) {
                signals.log_relay(format!("peer {} uses the phone app: its messages are not read here", sender.0));
                // It may have spoken before it heard from this page.
                if signals.group_members.with_untracked(|members| members.is_host(sender.0)) {
                    announce_this_page(sender.0, signals);
                }
            }
        }
    }
}

/// True when it was not known before.
fn note_peer_program(peer_id: u32, program: PeerProgram, signals: FieldSignals) -> bool {
    signals.group_members.try_update(|members| members.on_peer_program_known(peer_id, program)).unwrap_or(false)
}

/// Tells a peer that this is the page, not the phone app: whoever can read
/// this can also read the calls. A joiner says it first, the host answers.
fn announce_this_page(peer_id: u32, signals: FieldSignals) {
    let Some(local_peer_id) = local_peer_id() else { return };
    let announcement = build_heartbeat(local_peer_id, 0, device_sample_index_now(), signals.capture_gap_count.get_untracked());
    if let Err(error) = send_sealed_message_to(NodeId(peer_id), &announcement) {
        signals.log_relay(format!("announcement to {peer_id} not sent: {error}"));
    }
}

fn announce_to_silent_host(announcements: &mut HostAnnouncements, signals: FieldSignals) {
    let phase = signals.session_phase.get_untracked();
    let awaits_host = signals.group_members.with_untracked(|members| members.awaits_what_the_host_runs(phase));
    if announcements.take_due(awaits_host, js_sys::Date::now()) {
        if let Some(host_peer_id) = signals.group_members.with_untracked(GroupMembers::host_peer_id) {
            announce_this_page(host_peer_id, signals);
        }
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

/// Replaces an ended code. The session and everyone in it stay.
pub async fn renew_join_code(signals: FieldSignals) {
    let Some(join_code) = ACTIVE_RELAY.with(|slot| slot.borrow().as_ref().and_then(|active| active.join_code.clone())) else {
        return;
    };
    let JoinCodeState::Ended { end, renewing: false, .. } = signals.join_code.get_untracked() else { return };
    let attempt_number = CURRENT_ATTEMPT_NUMBER.with(Cell::get);
    signals.join_code.set(JoinCodeState::Ended { end, renewing: true, renewal_failure: None });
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
        Err(failure) => signals.join_code.set(JoinCodeState::Ended { end, renewing: false, renewal_failure: Some(failure) }),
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
    let mut exchange = JoinerKeyExchange::new(join_code, session_id);
    driver.set_event_sink(move |event| {
        if !sink_attempt.is_current() {
            return;
        }
        let signals = sink_attempt.signals;
        handle_common_event(&event, &sink_attempt);
        if signals.session_phase.get_untracked().session_key_installed() {
            return;
        }
        match exchange.on_relay_event(&event, &mut rng) {
            JoinerAction::Nothing => {}
            JoinerAction::WaitForHost => sink_attempt.set_step(SessionEntryStep::WaitingForHost),
            JoinerAction::StartWithHost { host_peer_id, flight } => {
                sink_attempt.set_step(SessionEntryStep::CheckingCode);
                sink_driver.with_session(|session, _now| session.discard_queued_key_exchange_flights());
                send_key_exchange_flight(&sink_driver, host_peer_id, flight, signals);
                signals.log_relay("sent SPAKE2 flight 1 to host".to_string());
            }
            JoinerAction::SendToHost { host_peer_id, flight } => send_key_exchange_flight(&sink_driver, host_peer_id, flight, signals),
            JoinerAction::InstallSessionKey(key) => {
                sink_driver.with_session(|session, _now| session.install_session_key(&key, &session_id));
                sink_attempt.set_in_session(provisional_peer_id, true);
                signals.log_relay("join code accepted; session key installed".to_string());
            }
            JoinerAction::Fail(RelayJoinExchangeError::RejectedByHost) => sink_attempt.fail(SessionEntryFailure::CodeRefusedByHost),
            JoinerAction::Fail(error) => {
                signals.log_relay(format!("key exchange error: {error:?}"));
                sink_attempt.fail(SessionEntryFailure::CodeCheckFailed);
            }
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
/// Returns the peer id it went to.
pub fn send_sealed_message(message: &FieldMessage) -> Result<u32, String> {
    let (driver, is_host) = active_driver().ok_or("no relay session")?;
    let recipient = if is_host {
        BROADCAST_PEER_ID
    } else {
        driver.with_session(|session, _now| session.host_peer_id()).ok_or("the host is not known")?
    };
    send_sealed_message_to(NodeId(recipient), message).map(|()| recipient)
}

fn send_sealed_message_to(recipient: NodeId, message: &FieldMessage) -> Result<(), String> {
    let (driver, _is_host) = active_driver().ok_or("no relay session")?;
    driver
        .with_session(|session, _now| session.send_message(recipient, message))
        .map_err(|error| error.to_string())
}

/// Sends one identified sound. Whoever would miss it must be told so.
pub fn share_detection(message: &FieldMessage, signals: FieldSignals) {
    let host_is_missing = signals.session_phase.get_untracked().is_joined_to_a_host()
        && !signals.group_members.with_untracked(GroupMembers::host_is_connected);
    let sent = if host_is_missing { Err("the host is not connected".to_string()) } else { send_sealed_message(message) };
    match sent {
        Ok(recipient_peer_id) => ACTIVE_RELAY.with(|slot| {
            if let Some(active) = slot.borrow().as_ref() {
                active.sounds_underway.borrow_mut().on_sent(recipient_peer_id, js_sys::Date::now());
            }
        }),
        Err(error) => {
            signals.log_relay(format!("detection not sent: {error}"));
            signals.unsent_sounds.update(|unsent| unsent.not_sent += 1);
        }
    }
}

/// This phone's relay peer id, used as the sender `NodeId` in messages.
pub fn local_peer_id() -> Option<u32> {
    active_driver().map(|(driver, _is_host)| driver.with_session(|session, _now| session.local_peer_id()))
}

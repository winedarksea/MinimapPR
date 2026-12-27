//! What hosting and joining both need before a relay connection exists.

use minimappr_transport::web_websocket::{BrowserCryptoRandomSource, WebRelayError};

use super::session_phase::{SessionEntryFailure, SessionRole};

pub fn random_source() -> Result<BrowserCryptoRandomSource, SessionEntryFailure> {
    BrowserCryptoRandomSource::from_global().ok_or(SessionEntryFailure::BrowserHasNoWebCrypto)
}

/// Sender sequences must exceed anything this peer id sent before in the
/// session (receivers' replay windows); wall-clock milliseconds survive a
/// page reload, the case relay.md flags as open for shells.
pub fn initial_sender_sequence() -> u64 {
    js_sys::Date::now() as u64
}

/// Keeps only what is safe to show; see `SessionEntryFailure`.
pub fn entry_failure(role: SessionRole, error: WebRelayError) -> SessionEntryFailure {
    match error {
        WebRelayError::Status { status_code, .. } => SessionEntryFailure::from_relay_status(role, status_code),
        WebRelayError::Http(_) | WebRelayError::WebSocket(_) | WebRelayError::Transport(_) => SessionEntryFailure::RelayUnreachable,
    }
}

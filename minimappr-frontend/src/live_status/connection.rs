//! The live event socket. The polls work without it, so losing it says nothing
//! about the sensors or the detection.

use super::StatusTone;
use crate::state::WsStatus;

pub fn connection_text(status: &WsStatus) -> &'static str {
    match status {
        WsStatus::Connecting => "Connecting…",
        WsStatus::Connected => "Connected",
        WsStatus::Reconnecting | WsStatus::Disconnected => "Not connected",
    }
}

pub fn connection_tone(status: &WsStatus) -> StatusTone {
    match status {
        WsStatus::Connecting | WsStatus::Connected => StatusTone::Neutral,
        WsStatus::Reconnecting | WsStatus::Disconnected => StatusTone::Warning,
    }
}

pub fn connection_explanation(status: &WsStatus) -> &'static str {
    match status {
        WsStatus::Connecting | WsStatus::Connected => "New events are shown at once",
        WsStatus::Reconnecting | WsStatus::Disconnected => {
            "New events are shown a few seconds late, with the next refresh. Trying to connect again."
        }
    }
}

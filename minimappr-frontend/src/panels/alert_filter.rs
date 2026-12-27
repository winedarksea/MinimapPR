//! Which alerts the list shows, and which loads it therefore depends on.

use crate::api::HANDLED_ALERT_LIST_LIMIT;
use crate::state::alert_feed::{alert_status, is_open_alert};
use crate::state::Alert;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AlertFilter {
    Open,
    Sent,
    ActionFailed,
    Acked,
    Dismissed,
    All,
}

impl AlertFilter {
    pub const ALL: [Self; 6] =
        [Self::Open, Self::Sent, Self::ActionFailed, Self::Acked, Self::Dismissed, Self::All];

    pub fn label(self) -> &'static str {
        match self {
            Self::Open => "Open",
            Self::Sent => "Sent",
            Self::ActionFailed => "Action failed",
            Self::Acked => "Acknowledged",
            Self::Dismissed => "Dismissed",
            Self::All => "All",
        }
    }

    pub fn shows_open_alerts(self) -> bool {
        matches!(self, Self::Open | Self::Sent | Self::ActionFailed | Self::All)
    }

    pub fn shows_handled_alerts(self) -> bool {
        matches!(self, Self::Acked | Self::Dismissed | Self::All)
    }

    /// Only for a list that is known to be empty.
    pub fn none_text(self) -> String {
        match self {
            Self::Open => "No open alerts".to_string(),
            Self::Sent => "No open alerts with status sent".to_string(),
            Self::ActionFailed => "No open alerts with a failed action".to_string(),
            Self::Acked => format!("No acknowledged alerts among the newest {HANDLED_ALERT_LIST_LIMIT} handled ones"),
            Self::Dismissed => format!("No dismissed alerts among the newest {HANDLED_ALERT_LIST_LIMIT} handled ones"),
            Self::All => "No alerts".to_string(),
        }
    }

    pub fn matches(self, alert: &Alert) -> bool {
        match self {
            Self::Open => is_open_alert(alert),
            Self::Sent => alert_status(alert) == "sent",
            Self::ActionFailed => alert_status(alert) == "action_failed",
            Self::Acked => alert_status(alert) == "acknowledged",
            Self::Dismissed => alert_status(alert) == "dismissed",
            Self::All => true,
        }
    }
}

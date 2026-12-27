//! How the system is doing, for the ribbon of the live map, the strip of the other
//! pages and the warnings on the map. Connection, sensor coverage and detection are
//! separate states: each may fail alone. Every state has words, not only a colour.

pub mod chips;
pub mod connection;
pub mod detection_state;
pub mod node_counts;
pub mod open_alerts;
pub mod warnings;

use crate::event_text::duration_text;
use crate::state::feed_health::{FeedAvailability, FeedHealth};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StatusTone {
    Ok,
    #[default]
    Neutral,
    Warning,
    Danger,
}

impl StatusTone {
    pub fn class(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Neutral => "neutral",
            Self::Warning => "warn",
            Self::Danger => "danger",
        }
    }

    /// Name of the symbol that tells a problem without its colour.
    pub fn problem_icon(self) -> Option<&'static str> {
        match self {
            Self::Ok | Self::Neutral => None,
            Self::Warning => Some("warning"),
            Self::Danger => Some("error"),
        }
    }

    /// Old data can still tell of a problem, but not that all is well.
    pub fn when_old(self) -> Self {
        match self {
            Self::Ok => Self::Neutral,
            tone => tone,
        }
    }
}

/// "40 s old" for data that is shown although its feed no longer answers.
pub fn old_data_text(health: &FeedHealth, now_ms: f64) -> Option<String> {
    match health.availability() {
        FeedAvailability::Stale { .. } => {
            health.data_age_seconds(now_ms).map(|age| format!("{} old", duration_text(age)))
        }
        FeedAvailability::Loading | FeedAvailability::Failed { .. } | FeedAvailability::Current => None,
    }
}

/// Instead of a value that never arrived.
pub fn missing_value_text(availability: &FeedAvailability) -> &'static str {
    match availability {
        FeedAvailability::Failed { .. } => "Not loaded",
        _ => "Loading…",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_data_of_a_failing_feed_is_called_old_and_its_age_grows() {
        let mut health = FeedHealth { last_success_ms: Some(1_000.0), ..FeedHealth::default() };
        assert_eq!(old_data_text(&health, 41_000.0), None);
        health.last_error = Some("HTTP 503".to_string());
        assert_eq!(old_data_text(&health, 41_000.0).as_deref(), Some("40 s old"));
        assert_eq!(old_data_text(&health, 181_000.0).as_deref(), Some("3 min old"));
        assert_eq!(StatusTone::Ok.when_old(), StatusTone::Neutral);
    }
}

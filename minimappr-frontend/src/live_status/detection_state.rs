//! Whether calls are being detected, from the fusion status.

use super::StatusTone;
use crate::event_text::duration_text;
use crate::state::FusionStatus;

const LAG_WARNING_SECONDS: f64 = 3.0;
const LAG_DANGER_SECONDS: f64 = 10.0;

#[derive(Clone, Debug, PartialEq)]
pub enum DetectionState {
    /// The server answered without saying it.
    NotReported,
    /// Sounds still trigger, but no detection comes out. `None`: none since the server started.
    Stopped { seconds_since_last_detection: Option<f64> },
    Behind { seconds: f64 },
    KeepingUp,
}

impl DetectionState {
    pub fn of(status: &FusionStatus) -> Self {
        match status.health.active_drought {
            None => return Self::NotReported,
            Some(true) => {
                return Self::Stopped { seconds_since_last_detection: status.health.seconds_since_last_emission }
            }
            Some(false) => {}
        }
        // No value: nothing is waiting to be processed.
        match status.realtime.pipeline_seconds_behind_realtime {
            Some(seconds) if seconds > LAG_WARNING_SECONDS => Self::Behind { seconds },
            _ => Self::KeepingUp,
        }
    }

    pub fn text(&self) -> String {
        match self {
            Self::NotReported => "Not known".to_string(),
            Self::Stopped { .. } => "Stopped (drought)".to_string(),
            Self::Behind { seconds } => format!("{} behind", duration_text(*seconds)),
            Self::KeepingUp => "Running".to_string(),
        }
    }

    pub fn tone(&self) -> StatusTone {
        match self {
            Self::NotReported => StatusTone::Warning,
            Self::Stopped { .. } => StatusTone::Danger,
            Self::Behind { seconds } if *seconds > LAG_DANGER_SECONDS => StatusTone::Danger,
            Self::Behind { .. } => StatusTone::Warning,
            Self::KeepingUp => StatusTone::Ok,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(health: serde_json::Value, lag: Option<f64>) -> DetectionState {
        let status = serde_json::json!({"health": health, "realtime": {"pipeline_seconds_behind_realtime": lag}});
        DetectionState::of(&serde_json::from_value(status).unwrap())
    }

    #[test]
    fn a_drought_is_a_stop_however_small_the_lag() {
        let stopped = state(serde_json::json!({"active_drought": true, "seconds_since_last_emission": 700.0}), Some(0.2));
        assert_eq!(stopped, DetectionState::Stopped { seconds_since_last_detection: Some(700.0) });
        assert_eq!((stopped.text().as_str(), stopped.tone()), ("Stopped (drought)", StatusTone::Danger));
    }

    #[test]
    fn a_quiet_or_slow_pipeline_is_not_stopped_and_a_missing_report_is_not_fine() {
        let healthy = serde_json::json!({"active_drought": false});
        assert_eq!(state(healthy.clone(), None), DetectionState::KeepingUp);
        assert_eq!(state(healthy.clone(), Some(4.0)).tone(), StatusTone::Warning);
        assert_eq!(state(healthy, Some(75.0)).text(), "1 min behind");
        assert_eq!(state(serde_json::json!({}), Some(0.2)).text(), "Not known");
    }
}

//! Whether calls are being detected, from the fusion status, its age and the nodes.

use super::node_counts::NodeCounts;
use super::StatusTone;
use crate::event_text::duration_text;
use crate::state::feed_health::FeedHealth;
use crate::state::{AppState, FusionStatus, PolledFeed};
use leptos::prelude::*;

const LAG_WARNING_SECONDS: f64 = 3.0;
const LAG_DANGER_SECONDS: f64 = 10.0;
/// One missed answer proves nothing. A server process that is gone answers no more.
const REPORT_TRUSTED_SECONDS: f64 = 15.0;
/// Longer ago than this, the last sound is no proof of how it is now, and its age is told.
const LAST_SOUND_PROVES_FOR_SECONDS: f64 = 300.0;

/// Too few to call it a stop: a stage that mostly works has 4 failures in a row now and then.
const FAILED_SOUNDS_TOLD_FROM: u32 = 4;

/// Why the server says that detection has stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    WorkersNotRunning,
    TriggersNotProcessed,
    ProcessingFails,
    /// Some sounds still get through.
    ProcessingMostlyFails,
    NotGiven,
}

impl StopReason {
    fn of(reported: Option<&str>) -> Self {
        match reported {
            Some("workers_not_running") => Self::WorkersNotRunning,
            Some("triggers_not_processed") => Self::TriggersNotProcessed,
            Some("processing_fails") => Self::ProcessingFails,
            Some("processing_mostly_fails") => Self::ProcessingMostlyFails,
            _ => Self::NotGiven,
        }
    }

    pub fn text(self) -> &'static str {
        match self {
            Self::WorkersNotRunning => "The part of the server that detects is not running.",
            Self::TriggersNotProcessed => "Sounds are heard, but they are not processed.",
            Self::ProcessingFails => "Sounds are heard, but processing them fails.",
            Self::ProcessingMostlyFails => "Processing fails for most sounds, so calls are missed.",
            Self::NotGiven => "Sounds are heard, but nothing comes out of them.",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DetectionState {
    /// The server answered without saying it.
    NotReported,
    /// The last report is too old to tell what is so now.
    ReportTooOld { seconds: f64 },
    /// `None`: no detection since the server started.
    Stopped {
        reason: StopReason,
        seconds_since_last_detection: Option<f64>,
        /// `None`: not known.
        seconds_since_stop_began: Option<f64>,
    },
    Behind { seconds: f64 },
    /// It works, but there is nothing to hear with.
    NoSensorOnline,
    /// Sounds are processed, and none was a call: usual on a quiet site.
    NothingRecognised,
    /// For a while nothing went through, and all that was heard failed.
    LastSoundsFailed { count: u32 },
    /// No fault is known, but no sound went through yet either.
    NothingExaminedYet,
    /// It worked when there was something to hear, which is long ago.
    NothingHeardLately { seconds: f64 },
    KeepingUp,
}

impl DetectionState {
    fn reported(status: &FusionStatus) -> Self {
        let health = &status.health;
        match health.active_drought {
            None => return Self::NotReported,
            Some(true) => {
                return Self::Stopped {
                    reason: StopReason::of(health.detection_stop_reason.as_deref()),
                    seconds_since_last_detection: health.seconds_since_last_emission,
                    seconds_since_stop_began: health.seconds_since_stop_began,
                }
            }
            Some(false) => {}
        }
        let has_recent_proof =
            health.seconds_since_last_examined_sound.is_some_and(|seconds| seconds <= LAST_SOUND_PROVES_FOR_SECONDS);
        // No value: nothing is waiting to be processed.
        match status.realtime.pipeline_seconds_behind_realtime {
            Some(seconds) if seconds > LAG_WARNING_SECONDS => Self::Behind { seconds },
            _ if !has_recent_proof && health.failed_sounds_since_last_examined >= FAILED_SOUNDS_TOLD_FROM => {
                Self::LastSoundsFailed { count: health.failed_sounds_since_last_examined }
            }
            _ if health.has_examined_a_sound == Some(false) => Self::NothingExaminedYet,
            _ => match health.seconds_since_last_examined_sound {
                Some(seconds) if seconds > LAST_SOUND_PROVES_FOR_SECONDS => Self::NothingHeardLately { seconds },
                _ if health.sounds_heard_none_recognised => Self::NothingRecognised,
                _ => Self::KeepingUp,
            },
        }
    }

    /// `nodes`: `None` while they are not known.
    pub fn of(status: &FusionStatus, report_health: &FeedHealth, nodes: Option<NodeCounts>, now_ms: f64) -> Self {
        let failing_for_seconds = report_health.last_error.as_ref().and_then(|_| report_health.data_age_seconds(now_ms));
        match (Self::reported(status), failing_for_seconds) {
            // A stop that was reported is not taken back by silence.
            (stopped @ Self::Stopped { .. }, _) => stopped,
            (_, Some(seconds)) if seconds > REPORT_TRUSTED_SECONDS => Self::ReportTooOld { seconds },
            (
                Self::KeepingUp
                | Self::NothingRecognised
                | Self::LastSoundsFailed { .. }
                | Self::NothingExaminedYet
                | Self::NothingHeardLately { .. },
                _,
            ) if nodes.is_some_and(NodeCounts::hears_nothing) => Self::NoSensorOnline,
            (state, _) => state,
        }
    }

    pub fn text(&self) -> String {
        match self {
            Self::NotReported | Self::ReportTooOld { .. } => "Not known".to_string(),
            Self::Stopped { reason: StopReason::ProcessingMostlyFails, .. } => "Mostly failing".to_string(),
            Self::Stopped { .. } => "Stopped (drought)".to_string(),
            Self::Behind { seconds } => format!("{} behind", duration_text(*seconds)),
            Self::NoSensorOnline => "No sensor online".to_string(),
            Self::NothingRecognised => "Sounds heard, none recognised".to_string(),
            Self::LastSoundsFailed { count } => format!("Last {count} sounds failed"),
            Self::NothingExaminedYet => "No sounds processed yet".to_string(),
            Self::NothingHeardLately { seconds } => format!("Running, last sound {} ago", duration_text(*seconds)),
            Self::KeepingUp => "Running".to_string(),
        }
    }

    pub fn tone(&self) -> StatusTone {
        match self {
            Self::NotReported | Self::ReportTooOld { .. } | Self::NoSensorOnline => StatusTone::Warning,
            Self::Stopped { .. } => StatusTone::Danger,
            Self::Behind { .. } if self.is_far_behind() => StatusTone::Danger,
            Self::Behind { .. } | Self::LastSoundsFailed { .. } => StatusTone::Warning,
            Self::NothingRecognised | Self::NothingExaminedYet => StatusTone::Neutral,
            Self::NothingHeardLately { .. } | Self::KeepingUp => StatusTone::Ok,
        }
    }

    pub fn is_far_behind(&self) -> bool {
        matches!(self, Self::Behind { seconds } if *seconds > LAG_DANGER_SECONDS)
    }
}

/// `None` until the server has reported once.
pub fn detection_state_memo(state: &AppState, now_ms: ReadSignal<f64>) -> Memo<Option<DetectionState>> {
    let (fusion_status, nodes) = (state.fusion_status, state.nodes);
    let report_health = state.feed_health.of(PolledFeed::FusionStatus);
    let node_health = state.feed_health.of(PolledFeed::Nodes);
    let node_counts = Memo::new(move |_| {
        let have_loaded = node_health.with(|health| health.last_success_ms.is_some());
        have_loaded.then(|| nodes.with(|nodes| NodeCounts::of(nodes)))
    });
    Memo::new(move |_| {
        fusion_status.with(|status| {
            let status = status.as_ref()?;
            Some(report_health.with(|health| DetectionState::of(status, health, node_counts.get(), now_ms.get())))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW_MS: f64 = 100_000.0;

    fn reported(health: serde_json::Value, lag: Option<f64>) -> FusionStatus {
        let status = serde_json::json!({"health": health, "realtime": {"pipeline_seconds_behind_realtime": lag}});
        serde_json::from_value(status).unwrap()
    }

    fn state(health: serde_json::Value, lag: Option<f64>) -> DetectionState {
        DetectionState::reported(&reported(health, lag))
    }

    fn one_online() -> Option<NodeCounts> {
        Some(NodeCounts { online: 1, ..NodeCounts::default() })
    }

    #[test]
    fn a_drought_is_a_stop_however_small_the_lag() {
        let drought = serde_json::json!({
            "active_drought": true, "seconds_since_last_emission": 700.0, "detection_stop_reason": "processing_fails",
            "seconds_since_stop_began": 90.0,
        });
        let stopped = state(drought, Some(0.2));
        let reason = StopReason::ProcessingFails;
        let expected = DetectionState::Stopped {
            reason,
            seconds_since_last_detection: Some(700.0),
            seconds_since_stop_began: Some(90.0),
        };
        assert_eq!(stopped, expected);
        assert_eq!((stopped.text().as_str(), stopped.tone()), ("Stopped (drought)", StatusTone::Danger));
    }

    #[test]
    fn without_a_recent_sound_running_is_not_all_that_is_said() {
        let after = |health: serde_json::Value| {
            let mut all = serde_json::json!({"active_drought": false});
            all.as_object_mut().unwrap().extend(health.as_object().unwrap().clone());
            state(all, None)
        };
        let none_yet = after(serde_json::json!({"has_examined_a_sound": false}));
        assert_eq!((none_yet.text().as_str(), none_yet.tone()), ("No sounds processed yet", StatusTone::Neutral));
        assert_eq!(after(serde_json::json!({"has_examined_a_sound": null})), DetectionState::KeepingUp);
        let recent = serde_json::json!({"has_examined_a_sound": true, "seconds_since_last_examined_sound": 20.0});
        assert_eq!(after(recent), DetectionState::KeepingUp);
        let old = serde_json::json!({"has_examined_a_sound": true, "seconds_since_last_examined_sound": 7200.0,
            "sounds_heard_none_recognised": true});
        assert_eq!((after(old.clone()).text().as_str(), after(old).tone()), ("Running, last sound 2 h ago", StatusTone::Ok));
    }

    #[test]
    fn a_few_failed_sounds_are_told_only_when_nothing_went_through_for_a_while() {
        let after = |failed: u32, examined_seconds_ago: Option<f64>| {
            let health = serde_json::json!({"active_drought": false, "failed_sounds_since_last_examined": failed,
                "has_examined_a_sound": examined_seconds_ago.is_some(),
                "seconds_since_last_examined_sound": examined_seconds_ago});
            state(health, None)
        };
        let told = after(4, Some(14_400.0));
        assert_eq!((told.text().as_str(), told.tone()), ("Last 4 sounds failed", StatusTone::Warning));
        assert_eq!(after(4, None), DetectionState::LastSoundsFailed { count: 4 }, "none since the start");
        assert_eq!(after(3, None), DetectionState::NothingExaminedYet);
        assert_eq!(after(4, Some(20.0)), DetectionState::KeepingUp);
    }

    #[test]
    fn a_pipeline_that_mostly_fails_is_an_alarm_but_not_called_stopped() {
        let failing = state(
            serde_json::json!({"active_drought": true, "detection_stop_reason": "processing_mostly_fails"}),
            None,
        );
        assert_eq!((failing.text().as_str(), failing.tone()), ("Mostly failing", StatusTone::Danger));
    }

    #[test]
    fn a_quiet_or_slow_pipeline_is_not_stopped_and_a_missing_report_is_not_fine() {
        let healthy = serde_json::json!({"active_drought": false});
        assert_eq!(state(healthy.clone(), None), DetectionState::KeepingUp);
        assert_eq!(state(healthy.clone(), Some(4.0)).tone(), StatusTone::Warning);
        assert_eq!(state(healthy.clone(), Some(11.0)).tone(), StatusTone::Danger);
        assert_eq!(state(healthy, Some(75.0)).text(), "1 min behind");
        assert_eq!(state(serde_json::json!({}), Some(0.2)).text(), "Not known");
    }

    #[test]
    fn rejected_sounds_are_told_without_alarm_unless_there_is_lag() {
        let quiet = serde_json::json!({"active_drought": false, "sounds_heard_none_recognised": true});
        let state_when_quiet = state(quiet.clone(), None);
        assert_eq!(state_when_quiet.text(), "Sounds heard, none recognised");
        assert_eq!(state_when_quiet.tone(), StatusTone::Neutral);
        assert_eq!(state(quiet, Some(30.0)), DetectionState::Behind { seconds: 30.0 });
    }

    #[test]
    fn a_working_pipeline_without_a_sensor_online_is_not_called_running() {
        let running = reported(serde_json::json!({"active_drought": false}), None);
        let current = FeedHealth { last_success_ms: Some(NOW_MS), ..FeedHealth::default() };
        let with_nodes = |nodes| DetectionState::of(&running, &current, nodes, NOW_MS);
        assert_eq!(with_nodes(one_online()), DetectionState::KeepingUp);
        assert_eq!(with_nodes(None), DetectionState::KeepingUp, "the nodes have their own chip");
        assert_eq!(with_nodes(Some(NodeCounts::default())), DetectionState::NoSensorOnline);
        let offline = NodeCounts { offline: 2, unknown: 1, ..NodeCounts::default() };
        assert_eq!(with_nodes(Some(offline)), DetectionState::NoSensorOnline);
        let degraded = NodeCounts { degraded: 1, ..NodeCounts::default() };
        assert_eq!(with_nodes(Some(degraded)), DetectionState::KeepingUp, "degraded nodes still hear");
    }

    #[test]
    fn a_report_that_is_not_renewed_ends_running_but_not_a_stop() {
        let failing_since = |seconds: f64| FeedHealth {
            last_success_ms: Some(NOW_MS - seconds * 1_000.0),
            last_error: Some("HTTP 503".to_string()),
            ..FeedHealth::default()
        };
        let running = reported(serde_json::json!({"active_drought": false}), None);
        let after = |seconds| DetectionState::of(&running, &failing_since(seconds), one_online(), NOW_MS);
        assert_eq!(after(4.0), DetectionState::KeepingUp);
        assert_eq!((after(40.0).text().as_str(), after(40.0).tone()), ("Not known", StatusTone::Warning));
        let stopped = reported(serde_json::json!({"active_drought": true}), None);
        let stopped = DetectionState::of(&stopped, &failing_since(40.0), one_online(), NOW_MS);
        assert!(matches!(stopped, DetectionState::Stopped { .. }));
    }
}

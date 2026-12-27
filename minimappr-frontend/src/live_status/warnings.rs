//! What a person looking at the map must know before trusting it.

use super::detection_state::{DetectionState, StopReason};
use super::node_counts::NodeCounts;
use super::StatusTone;
use crate::event_text::duration_text;
use crate::state::feed_health::{FeedAvailability, FeedHealth};
use crate::state::PolledFeed;

/// The feeds behind the live map page. Not the configuration, which is loaded once
/// and has its own notice on its page.
pub const WATCHED_FEEDS: [PolledFeed; 13] = [
    PolledFeed::Nodes,
    PolledFeed::Tracks,
    PolledFeed::Detections,
    PolledFeed::BirdEntities,
    PolledFeed::OmniDetectionSummaries,
    PolledFeed::Alerts,
    PolledFeed::HandledAlerts,
    PolledFeed::Transcripts,
    PolledFeed::Zones,
    PolledFeed::ZoneOccupancy,
    PolledFeed::Overlays,
    PolledFeed::CopStatus,
    PolledFeed::FusionStatus,
];

fn feed_name(feed: PolledFeed) -> &'static str {
    match feed {
        PolledFeed::Nodes => "nodes",
        PolledFeed::Tracks => "tracks",
        PolledFeed::Detections => "detections",
        PolledFeed::OmniDetectionSummaries => "sounds heard per node",
        PolledFeed::CopStatus => "status summary",
        PolledFeed::FusionStatus => "detection state",
        PolledFeed::Alerts => "open alerts",
        PolledFeed::HandledAlerts => "handled alerts",
        PolledFeed::Config => "configuration",
        PolledFeed::Zones => "zones",
        PolledFeed::Overlays => "map overlays",
        PolledFeed::ZoneOccupancy => "zone occupancy",
        PolledFeed::BirdEntities => "sound sources",
        PolledFeed::Transcripts => "speech",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarningKind {
    NoData,
    DetectionStopped,
    DetectionMostlyFails,
    DetectionFarBehind,
    DetectionNotKnown,
    NoSensorOnline,
    NoSensorRegistered,
    FeedsNotUpdating,
    UnreadableRecords,
}

impl WarningKind {
    pub fn headline(self) -> &'static str {
        match self {
            Self::NoData => "No data from the server",
            Self::DetectionStopped => "Detection has stopped",
            Self::DetectionMostlyFails => "Most sounds fail in processing",
            Self::DetectionFarBehind => "Detection is far behind",
            Self::NoSensorOnline => "No sensor is online",
            Self::NoSensorRegistered => "There is no sensor yet",
            Self::DetectionNotKnown => "It is not known whether detection is running",
            Self::FeedsNotUpdating => "Not everything here is up to date",
            Self::UnreadableRecords => "Some records could not be read",
        }
    }

    pub fn tone(self) -> StatusTone {
        match self {
            Self::NoData
            | Self::DetectionStopped
            | Self::DetectionMostlyFails
            | Self::DetectionFarBehind
            | Self::NoSensorOnline => StatusTone::Danger,
            Self::DetectionNotKnown | Self::NoSensorRegistered | Self::FeedsNotUpdating | Self::UnreadableRecords => {
                StatusTone::Warning
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MapWarning {
    pub kind: WarningKind,
    pub detail: String,
}

fn no_data_detail(feeds: &[(PolledFeed, FeedHealth)], now_ms: f64) -> String {
    let reason = feeds.iter().find_map(|(_, health)| health.last_error.as_deref()).unwrap_or("no reason given");
    let newest_age = feeds.iter().filter_map(|(_, health)| health.data_age_seconds(now_ms)).reduce(f64::min);
    match newest_age {
        Some(age) => format!("What you see was loaded {} ago or earlier ({reason}). Trying again.", duration_text(age)),
        None => format!("Nothing has been loaded yet ({reason}). Trying again."),
    }
}

fn detection_stop_kind(reason: StopReason) -> WarningKind {
    match reason {
        StopReason::ProcessingMostlyFails => WarningKind::DetectionMostlyFails,
        _ => WarningKind::DetectionStopped,
    }
}

fn detection_stopped_detail(
    reason: StopReason,
    seconds_since_last_detection: Option<f64>,
    seconds_since_stop_began: Option<f64>,
    status_age_seconds: Option<f64>,
) -> String {
    let last_detection = match (reason, seconds_since_last_detection) {
        (StopReason::ProcessingMostlyFails, Some(seconds)) => format!("Last detection {} ago.", duration_text(seconds)),
        (_, Some(seconds)) => format!("No detection for {} (drought).", duration_text(seconds)),
        (_, None) => "No detection since the server started (drought).".to_string(),
    };
    let began = match (reason, seconds_since_stop_began) {
        (StopReason::ProcessingMostlyFails, Some(seconds)) => {
            format!(" It began {} ago or earlier.", duration_text(seconds))
        }
        (_, Some(seconds)) => format!(" It began {} ago.", duration_text(seconds)),
        (_, None) => String::new(),
    };
    let last_known = status_age_seconds.map(|age| format!(" Last known {} ago.", duration_text(age))).unwrap_or_default();
    format!("{} {last_detection}{began}{last_known}", reason.text())
}

fn sensor_warning(nodes: NodeCounts) -> Option<MapWarning> {
    if !nodes.hears_nothing() {
        return None;
    }
    let count = nodes.offline + nodes.self_test_failed + nodes.unknown;
    if count == 0 {
        let detail = "Nothing can be heard. Add a node under Settings > Nodes.".to_string();
        return Some(MapWarning { kind: WarningKind::NoSensorRegistered, detail });
    }
    let states: Vec<String> = [
        (nodes.offline, "offline"),
        (nodes.self_test_failed, "with a failed self-test"),
        (nodes.unknown, "of unknown health"),
    ]
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, health)| format!("{count} {health}"))
        .collect();
    Some(MapWarning { kind: WarningKind::NoSensorOnline, detail: format!("Nothing is heard: {}.", states.join(", ")) })
}

/// `feeds`: the watched feeds with their health. `detection`: from the last answer, if any.
/// `nodes`: `None` until they have loaded.
pub fn map_warnings(
    feeds: &[(PolledFeed, FeedHealth)],
    detection: Option<&DetectionState>,
    nodes: Option<NodeCounts>,
    now_ms: f64,
) -> Vec<MapWarning> {
    let mut warnings = Vec::new();
    let failing: Vec<&(PolledFeed, FeedHealth)> =
        feeds.iter().filter(|(_, health)| health.last_error.is_some()).collect();
    let nothing_arrives = !feeds.is_empty() && failing.len() == feeds.len();
    if nothing_arrives {
        warnings.push(MapWarning { kind: WarningKind::NoData, detail: no_data_detail(feeds, now_ms) });
    }

    let fusion = feeds.iter().find(|(feed, _)| *feed == PolledFeed::FusionStatus).map(|(_, health)| health);
    let fusion_availability = fusion.map(FeedHealth::availability);
    match (detection, &fusion_availability) {
        (
            Some(DetectionState::Stopped { reason, seconds_since_last_detection, seconds_since_stop_began }),
            availability,
        ) => {
            let status_age_seconds = match availability {
                Some(FeedAvailability::Stale { .. }) => fusion.and_then(|health| health.data_age_seconds(now_ms)),
                _ => None,
            };
            warnings.push(MapWarning {
                kind: detection_stop_kind(*reason),
                detail: detection_stopped_detail(
                    *reason,
                    *seconds_since_last_detection,
                    *seconds_since_stop_began,
                    status_age_seconds,
                ),
            });
        }
        (None, Some(FeedAvailability::Failed { reason })) if !nothing_arrives => warnings.push(MapWarning {
            kind: WarningKind::DetectionNotKnown,
            detail: format!("The detection state could not be loaded ({reason}). Trying again."),
        }),
        (Some(DetectionState::ReportTooOld { seconds }), _) if !nothing_arrives => warnings.push(MapWarning {
            kind: WarningKind::DetectionNotKnown,
            detail: format!("The last report is {} old. Trying again.", duration_text(*seconds)),
        }),
        (Some(state @ DetectionState::Behind { seconds }), _) if state.is_far_behind() => warnings.push(MapWarning {
            kind: WarningKind::DetectionFarBehind,
            detail: format!("Sounds are processed {} after they were heard.", duration_text(*seconds)),
        }),
        (Some(DetectionState::NotReported), _) if !nothing_arrives => warnings.push(MapWarning {
            kind: WarningKind::DetectionNotKnown,
            detail: "The server does not report it.".to_string(),
        }),
        _ => {}
    }

    if !nothing_arrives {
        warnings.extend(nodes.and_then(sensor_warning));
    }

    // Not said twice.
    let detection_not_known = warnings.iter().any(|warning| warning.kind == WarningKind::DetectionNotKnown);
    let not_updating: Vec<String> = failing
        .into_iter()
        .filter(|(feed, _)| !(detection_not_known && *feed == PolledFeed::FusionStatus))
        .map(|(feed, health)| match health.data_age_seconds(now_ms) {
            Some(age) => format!("{} ({} old)", feed_name(*feed), duration_text(age)),
            None => format!("{} (not loaded)", feed_name(*feed)),
        })
        .collect();
    if !nothing_arrives && !not_updating.is_empty() {
        warnings.push(MapWarning {
            kind: WarningKind::FeedsNotUpdating,
            detail: format!("Failing: {}. Trying again.", not_updating.join(", ")),
        });
    }

    let unreadable: Vec<String> = feeds
        .iter()
        .filter(|(_, health)| health.unreadable_record_count > 0)
        .map(|(feed, health)| format!("{} ({})", feed_name(*feed), health.unreadable_record_count))
        .collect();
    if !unreadable.is_empty() {
        warnings.push(MapWarning {
            kind: WarningKind::UnreadableRecords,
            detail: format!("They are missing here: {}.", unreadable.join(", ")),
        });
    }
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW_MS: f64 = 100_000.0;

    fn current() -> FeedHealth {
        FeedHealth { last_success_ms: Some(NOW_MS), ..FeedHealth::default() }
    }

    fn failing(last_success_ms: Option<f64>) -> FeedHealth {
        FeedHealth { last_success_ms, last_error: Some("HTTP 503".to_string()), ..FeedHealth::default() }
    }

    /// All feeds current, but for the given ones.
    fn feeds(changed: &[(PolledFeed, FeedHealth)]) -> Vec<(PolledFeed, FeedHealth)> {
        let health_of = |feed| changed.iter().find(|(other, _)| *other == feed).map_or_else(current, |(_, health)| health.clone());
        WATCHED_FEEDS.map(|feed| (feed, health_of(feed))).to_vec()
    }

    fn one_online() -> Option<NodeCounts> {
        Some(NodeCounts { online: 1, ..NodeCounts::default() })
    }

    fn kinds(warnings: &[MapWarning]) -> Vec<WarningKind> {
        warnings.iter().map(|warning| warning.kind).collect()
    }

    #[test]
    fn a_quiet_healthy_system_and_one_that_still_loads_have_no_warning() {
        assert_eq!(map_warnings(&feeds(&[]), Some(&DetectionState::KeepingUp), one_online(), NOW_MS), []);
        let loading = WATCHED_FEEDS.map(|feed| (feed, FeedHealth::default()));
        assert_eq!(map_warnings(&loading, None, one_online(), NOW_MS), []);
    }

    #[test]
    fn a_drought_warns_and_tells_when_its_report_is_old() {
        let stopped = DetectionState::Stopped {
            reason: StopReason::NotGiven,
            seconds_since_last_detection: Some(720.0),
            seconds_since_stop_began: Some(600.0),
        };
        let warnings = map_warnings(&feeds(&[]), Some(&stopped), one_online(), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionStopped]);
        assert!(warnings[0].detail.contains("for 12 min"));
        assert!(warnings[0].detail.contains("It began 10 min ago."));
        let old = feeds(&[(PolledFeed::FusionStatus, failing(Some(NOW_MS - 40_000.0)))]);
        let warnings = map_warnings(&old, Some(&stopped), one_online(), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionStopped, WarningKind::FeedsNotUpdating]);
        assert!(warnings[0].detail.contains("Last known 40 s ago"));
    }

    #[test]
    fn a_pipeline_that_mostly_fails_does_not_claim_that_nothing_is_detected() {
        let failing = DetectionState::Stopped {
            reason: StopReason::ProcessingMostlyFails,
            seconds_since_last_detection: Some(5.0),
            seconds_since_stop_began: None,
        };
        let warnings = map_warnings(&feeds(&[]), Some(&failing), one_online(), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionMostlyFails]);
        assert!(warnings[0].detail.ends_with("calls are missed. Last detection 5 s ago."), "{}", warnings[0].detail);
    }

    #[test]
    fn failing_feeds_are_named_with_their_age() {
        let some = feeds(&[
            (PolledFeed::Overlays, failing(None)),
            (PolledFeed::BirdEntities, failing(Some(NOW_MS - 40_000.0))),
            (PolledFeed::FusionStatus, failing(None)),
        ]);
        let warnings = map_warnings(&some, None, one_online(), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionNotKnown, WarningKind::FeedsNotUpdating]);
        assert_eq!(warnings[1].detail, "Failing: sound sources (40 s old), map overlays (not loaded). Trying again.");
    }

    #[test]
    fn a_silent_server_is_one_warning() {
        let all = |health: FeedHealth| WATCHED_FEEDS.map(|feed| (feed, health.clone()));
        let old = map_warnings(&all(failing(Some(NOW_MS - 40_000.0))), Some(&DetectionState::KeepingUp), one_online(), NOW_MS);
        assert_eq!(kinds(&old), [WarningKind::NoData]);
        assert!(old[0].detail.contains("40 s ago"));
        let never = map_warnings(&all(failing(None)), None, one_online(), NOW_MS);
        assert_eq!(kinds(&never), [WarningKind::NoData]);
        assert!(never[0].detail.contains("Nothing has been loaded yet"));
    }

    #[test]
    fn records_that_could_not_be_read_are_counted_by_feed() {
        let odd = FeedHealth { unreadable_record_count: 2, ..current() };
        let warnings = map_warnings(&feeds(&[(PolledFeed::Detections, odd)]), Some(&DetectionState::KeepingUp), one_online(), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::UnreadableRecords]);
        assert!(warnings[0].detail.contains("detections (2)"));
    }

    #[test]
    fn a_site_that_cannot_hear_warns_with_the_reason_but_not_before_the_nodes_loaded() {
        let running = Some(&DetectionState::KeepingUp);
        let warnings_with = |nodes| map_warnings(&feeds(&[]), running, nodes, NOW_MS);
        let deaf = warnings_with(Some(NodeCounts { offline: 2, unknown: 1, ..NodeCounts::default() }));
        assert_eq!(kinds(&deaf), [WarningKind::NoSensorOnline]);
        assert_eq!(deaf[0].detail, "Nothing is heard: 2 offline, 1 of unknown health.");
        assert_eq!(kinds(&warnings_with(Some(NodeCounts::default()))), [WarningKind::NoSensorRegistered]);
        assert_eq!(warnings_with(Some(NodeCounts { degraded: 1, offline: 2, ..NodeCounts::default() })), []);
        assert_eq!(warnings_with(None), []);
    }

    #[test]
    fn a_large_lag_and_a_report_that_is_too_old_warn_once() {
        let behind = |seconds| map_warnings(&feeds(&[]), Some(&DetectionState::Behind { seconds }), one_online(), NOW_MS);
        assert_eq!(behind(5.0), []);
        assert_eq!(kinds(&behind(75.0)), [WarningKind::DetectionFarBehind]);
        let old = feeds(&[(PolledFeed::FusionStatus, failing(Some(NOW_MS - 40_000.0)))]);
        let too_old = map_warnings(&old, Some(&DetectionState::ReportTooOld { seconds: 40.0 }), one_online(), NOW_MS);
        assert_eq!(kinds(&too_old), [WarningKind::DetectionNotKnown]);
        assert!(too_old[0].detail.contains("40 s old"));
    }
}

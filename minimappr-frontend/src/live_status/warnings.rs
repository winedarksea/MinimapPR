//! What a person looking at the map must know before trusting it.

use super::detection_state::DetectionState;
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
        PolledFeed::BirdEntities => "birds",
        PolledFeed::Transcripts => "speech",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarningKind {
    NoData,
    DetectionStopped,
    DetectionNotKnown,
    FeedsNotUpdating,
    UnreadableRecords,
}

impl WarningKind {
    pub fn headline(self) -> &'static str {
        match self {
            Self::NoData => "No data from the server",
            Self::DetectionStopped => "Detection has stopped",
            Self::DetectionNotKnown => "It is not known whether detection is running",
            Self::FeedsNotUpdating => "Not everything here is up to date",
            Self::UnreadableRecords => "Some records could not be read",
        }
    }

    pub fn tone(self) -> StatusTone {
        match self {
            Self::NoData | Self::DetectionStopped => StatusTone::Danger,
            Self::DetectionNotKnown | Self::FeedsNotUpdating | Self::UnreadableRecords => StatusTone::Warning,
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

fn detection_stopped_detail(seconds_since_last_detection: Option<f64>, status_age_seconds: Option<f64>) -> String {
    let since = match seconds_since_last_detection {
        Some(seconds) => format!("for {}", duration_text(seconds)),
        None => "since the server started".to_string(),
    };
    let last_known = status_age_seconds.map(|age| format!(" Last known {} ago.", duration_text(age))).unwrap_or_default();
    format!("Sounds are heard, but no detection has come out of them {since} (drought).{last_known}")
}

/// `feeds`: the watched feeds with their health. `detection`: from the last answer, if any.
pub fn map_warnings(
    feeds: &[(PolledFeed, FeedHealth)],
    detection: Option<&DetectionState>,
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
        (Some(DetectionState::Stopped { seconds_since_last_detection }), availability) => {
            let status_age_seconds = match availability {
                Some(FeedAvailability::Stale { .. }) => fusion.and_then(|health| health.data_age_seconds(now_ms)),
                _ => None,
            };
            warnings.push(MapWarning {
                kind: WarningKind::DetectionStopped,
                detail: detection_stopped_detail(*seconds_since_last_detection, status_age_seconds),
            });
        }
        (None, Some(FeedAvailability::Failed { reason })) if !nothing_arrives => warnings.push(MapWarning {
            kind: WarningKind::DetectionNotKnown,
            detail: format!("The detection state could not be loaded ({reason}). Trying again."),
        }),
        (Some(DetectionState::NotReported), _) if !nothing_arrives => warnings.push(MapWarning {
            kind: WarningKind::DetectionNotKnown,
            detail: "The server does not report it.".to_string(),
        }),
        _ => {}
    }

    let never_loaded_detection_state = |feed: PolledFeed, health: &FeedHealth| {
        feed == PolledFeed::FusionStatus && health.last_success_ms.is_none()
    };
    let not_updating: Vec<String> = failing
        .into_iter()
        .filter(|(feed, health)| !never_loaded_detection_state(*feed, health))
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

    fn kinds(warnings: &[MapWarning]) -> Vec<WarningKind> {
        warnings.iter().map(|warning| warning.kind).collect()
    }

    #[test]
    fn a_quiet_healthy_system_and_one_that_still_loads_have_no_warning() {
        assert_eq!(map_warnings(&feeds(&[]), Some(&DetectionState::KeepingUp), NOW_MS), []);
        let loading = WATCHED_FEEDS.map(|feed| (feed, FeedHealth::default()));
        assert_eq!(map_warnings(&loading, None, NOW_MS), []);
    }

    #[test]
    fn a_drought_warns_and_tells_when_its_report_is_old() {
        let stopped = DetectionState::Stopped { seconds_since_last_detection: Some(720.0) };
        let warnings = map_warnings(&feeds(&[]), Some(&stopped), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionStopped]);
        assert!(warnings[0].detail.contains("for 12 min"));
        let old = feeds(&[(PolledFeed::FusionStatus, failing(Some(NOW_MS - 40_000.0)))]);
        let warnings = map_warnings(&old, Some(&stopped), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionStopped, WarningKind::FeedsNotUpdating]);
        assert!(warnings[0].detail.contains("Last known 40 s ago"));
    }

    #[test]
    fn failing_feeds_are_named_with_their_age() {
        let some = feeds(&[
            (PolledFeed::Overlays, failing(None)),
            (PolledFeed::BirdEntities, failing(Some(NOW_MS - 40_000.0))),
            (PolledFeed::FusionStatus, failing(None)),
        ]);
        let warnings = map_warnings(&some, None, NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::DetectionNotKnown, WarningKind::FeedsNotUpdating]);
        assert_eq!(warnings[1].detail, "Failing: birds (40 s old), map overlays (not loaded). Trying again.");
    }

    #[test]
    fn a_silent_server_is_one_warning() {
        let all = |health: FeedHealth| WATCHED_FEEDS.map(|feed| (feed, health.clone()));
        let old = map_warnings(&all(failing(Some(NOW_MS - 40_000.0))), Some(&DetectionState::KeepingUp), NOW_MS);
        assert_eq!(kinds(&old), [WarningKind::NoData]);
        assert!(old[0].detail.contains("40 s ago"));
        let never = map_warnings(&all(failing(None)), None, NOW_MS);
        assert_eq!(kinds(&never), [WarningKind::NoData]);
        assert!(never[0].detail.contains("Nothing has been loaded yet"));
    }

    #[test]
    fn records_that_could_not_be_read_are_counted_by_feed() {
        let odd = FeedHealth { unreadable_record_count: 2, ..current() };
        let warnings = map_warnings(&feeds(&[(PolledFeed::Detections, odd)]), Some(&DetectionState::KeepingUp), NOW_MS);
        assert_eq!(kinds(&warnings), [WarningKind::UnreadableRecords]);
        assert!(warnings[0].detail.contains("detections (2)"));
    }
}

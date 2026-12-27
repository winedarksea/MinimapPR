//! Reconciles live websocket track events with the 3 s REST track poll.
//!
//! The poll used to replace `AppState::tracks` wholesale, so a live
//! `track_update` that arrived just before a poll response was overwritten by
//! an older DB row, a provisional (not-yet-persisted) track flickered off every
//! 3 s, and a `track_removed` track was resurrected by the next poll. The
//! ledger remembers which tracks were live-updated and which were removed so
//! the poll can merge instead of replace. Pure logic: callers pass wall-clock
//! milliseconds, which keeps this host-testable.

use super::models::Track;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

/// A track absent from the poll survives this long after its last live update.
/// The backend sends `track_removed` on stale/drop, so this only bounds a track
/// whose removal was missed (websocket reconnect gap). Longer than the poll
/// interval plus the backend's slowest stale window would hide nothing useful;
/// 30 s matches the map's dropped-track linger.
pub const LIVE_TRACK_POLL_ABSENCE_RETENTION_MS: f64 = 30_000.0;

/// A removal tombstone outlives its last suppression by this long. It only has
/// to cover poll responses already in flight (several poll intervals); while the
/// poll keeps returning the removed track, the tombstone keeps refreshing.
pub const REMOVED_TRACK_TOMBSTONE_RETENTION_MS: f64 = 10_000.0;

/// Backend `TrackRemovalReason` for a track that should never have been shown.
const RETRACTED_REMOVAL_REASON: &str = "retracted";

/// `{"type":"track_removed","track_id","reason","last_update_ns","server_time_ns"}`
/// from `minimappr/api/live_track_event_shapes.py`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct TrackRemovedEvent {
    pub track_id: String,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub last_update_ns: Option<i64>,
}

#[derive(Clone, Debug, PartialEq)]
struct RemovedTrackTombstone {
    /// Polled copies at or before this update are stale views of the removed
    /// track. `None` (or a retraction) suppresses every polled copy.
    last_update_ns: Option<i64>,
    retracted: bool,
    last_relevant_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct LiveTrackLedger {
    last_live_update_ms_by_track_id: HashMap<String, f64>,
    tombstones_by_track_id: HashMap<String, RemovedTrackTombstone>,
}

/// `None` sorts oldest, so any timestamped copy beats an untimestamped one.
fn is_strictly_newer(candidate_ns: Option<i64>, reference_ns: Option<i64>) -> bool {
    candidate_ns.unwrap_or(i64::MIN) > reference_ns.unwrap_or(i64::MIN)
}

impl LiveTrackLedger {
    fn tombstone_suppresses_poll(&self, polled: &Track) -> bool {
        let Some(tombstone) = self.tombstones_by_track_id.get(&polled.track_id) else {
            return false;
        };
        if tombstone.retracted || tombstone.last_update_ns.is_none() {
            return true;
        }
        !is_strictly_newer(polled.last_update_ns, tombstone.last_update_ns)
    }

    fn was_live_updated_within(&self, track_id: &str, now_ms: f64, window_ms: f64) -> bool {
        self.last_live_update_ms_by_track_id
            .get(track_id)
            .is_some_and(|updated_ms| now_ms - updated_ms <= window_ms)
    }

    fn prune(&mut self, now_ms: f64) {
        self.last_live_update_ms_by_track_id
            .retain(|_, updated_ms| now_ms - *updated_ms <= LIVE_TRACK_POLL_ABSENCE_RETENTION_MS);
        self.tombstones_by_track_id.retain(|_, tombstone| {
            now_ms - tombstone.last_relevant_ms <= REMOVED_TRACK_TOMBSTONE_RETENTION_MS
        });
    }
}

/// Apply a live `track_update`. Returns false when it was ignored as stale.
pub fn apply_live_track_update(
    tracks: &mut Vec<Track>,
    ledger: &mut LiveTrackLedger,
    incoming: Track,
    now_ms: f64,
) -> bool {
    if let Some(tombstone) = ledger.tombstones_by_track_id.get(&incoming.track_id) {
        // An update older than the removal is a reordered straggler; a newer one
        // means the backend deliberately republished the track.
        if tombstone.last_update_ns.is_some()
            && !is_strictly_newer(incoming.last_update_ns, tombstone.last_update_ns)
        {
            return false;
        }
        ledger.tombstones_by_track_id.remove(&incoming.track_id);
    }
    match tracks.iter_mut().find(|track| track.track_id == incoming.track_id) {
        Some(existing) if is_strictly_newer(existing.last_update_ns, incoming.last_update_ns) => {
            return false;
        }
        Some(existing) => {
            // Live events carry no tier; the one from REST still holds.
            let known_capability_tier = existing.capability_tier.take();
            *existing = incoming.clone();
            existing.capability_tier = existing.capability_tier.take().or(known_capability_tier);
        }
        None => tracks.push(incoming.clone()),
    }
    ledger
        .last_live_update_ms_by_track_id
        .insert(incoming.track_id, now_ms);
    true
}

/// Apply a live `track_removed`: drop the track and tombstone it so an
/// in-flight poll response cannot resurrect it.
pub fn apply_track_removed(
    tracks: &mut Vec<Track>,
    ledger: &mut LiveTrackLedger,
    removed: &TrackRemovedEvent,
    now_ms: f64,
) {
    let last_known_update_ns = tracks
        .iter()
        .find(|track| track.track_id == removed.track_id)
        .and_then(|track| track.last_update_ns);
    tracks.retain(|track| track.track_id != removed.track_id);
    ledger.last_live_update_ms_by_track_id.remove(&removed.track_id);
    ledger.tombstones_by_track_id.insert(
        removed.track_id.clone(),
        RemovedTrackTombstone {
            last_update_ns: removed.last_update_ns.or(last_known_update_ns),
            retracted: removed.reason.as_deref() == Some(RETRACTED_REMOVAL_REASON),
            last_relevant_ms: now_ms,
        },
    );
}

/// Merge one REST poll result into the live track list.
///
/// - a polled track wins only when strictly newer than a live-updated copy;
///   it then inherits the live-only `provisional` flag (REST never has it) and
///   the live `label_category` if the DB row has none yet;
/// - tombstoned tracks are skipped (and keep their tombstone alive);
/// - a track missing from the poll survives while it was live-updated within
///   `LIVE_TRACK_POLL_ABSENCE_RETENTION_MS` (e.g. provisional, not yet persisted).
pub fn merge_polled_tracks(
    current: &[Track],
    polled: Vec<Track>,
    ledger: &mut LiveTrackLedger,
    now_ms: f64,
) -> Vec<Track> {
    let current_by_id: HashMap<&str, &Track> =
        current.iter().map(|track| (track.track_id.as_str(), track)).collect();
    let mut merged_ids: HashSet<String> = HashSet::new();
    let mut merged: Vec<Track> = Vec::with_capacity(polled.len());

    for mut polled_track in polled {
        if ledger.tombstone_suppresses_poll(&polled_track) {
            if let Some(tombstone) = ledger.tombstones_by_track_id.get_mut(&polled_track.track_id) {
                tombstone.last_relevant_ms = now_ms;
            }
            continue;
        }
        if !merged_ids.insert(polled_track.track_id.clone()) {
            continue;
        }
        let live_copy = current_by_id
            .get(polled_track.track_id.as_str())
            .copied()
            .filter(|_| {
                ledger.was_live_updated_within(
                    &polled_track.track_id,
                    now_ms,
                    LIVE_TRACK_POLL_ABSENCE_RETENTION_MS,
                )
            });
        match live_copy {
            Some(live) if !is_strictly_newer(polled_track.last_update_ns, live.last_update_ns) => {
                let mut kept = live.clone();
                kept.capability_tier = polled_track.capability_tier.or(kept.capability_tier);
                merged.push(kept);
            }
            Some(live) => {
                polled_track.provisional = live.provisional;
                if polled_track.label_category.is_none() {
                    polled_track.label_category = live.label_category.clone();
                }
                merged.push(polled_track);
            }
            None => merged.push(polled_track),
        }
    }

    for track in current {
        if merged_ids.contains(&track.track_id) {
            continue;
        }
        if ledger.was_live_updated_within(&track.track_id, now_ms, LIVE_TRACK_POLL_ABSENCE_RETENTION_MS) {
            merged_ids.insert(track.track_id.clone());
            merged.push(track.clone());
        }
    }
    ledger.prune(now_ms);
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(track_id: &str, last_update_ns: i64) -> Track {
        serde_json::from_value(serde_json::json!({
            "track_id": track_id,
            "last_update_ns": last_update_ns,
            "label": "Drone",
        }))
        .unwrap()
    }

    fn provisional_track(track_id: &str, last_update_ns: i64) -> Track {
        let mut track = track(track_id, last_update_ns);
        track.provisional = true;
        track.label_category = Some("aerial".to_string());
        track
    }

    #[test]
    fn older_poll_does_not_overwrite_newer_live_update() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = Vec::new();
        apply_live_track_update(&mut tracks, &mut ledger, provisional_track("t1", 200), 0.0);
        let merged = merge_polled_tracks(&tracks, vec![track("t1", 100)], &mut ledger, 1_000.0);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].last_update_ns, Some(200));
        assert!(merged[0].provisional);
    }

    #[test]
    fn newer_poll_wins_but_keeps_live_only_fields() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = Vec::new();
        apply_live_track_update(&mut tracks, &mut ledger, provisional_track("t1", 100), 0.0);
        let merged = merge_polled_tracks(&tracks, vec![track("t1", 300)], &mut ledger, 1_000.0);
        assert_eq!(merged[0].last_update_ns, Some(300));
        assert!(merged[0].provisional);
        assert_eq!(merged[0].label_category.as_deref(), Some("aerial"));
    }

    #[test]
    fn the_capability_tier_from_rest_survives_live_updates() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = Vec::new();
        apply_live_track_update(&mut tracks, &mut ledger, track("t1", 200), 0.0);
        let mut polled = track("t1", 100);
        polled.capability_tier = Some("full_3d".to_string());
        let mut merged = merge_polled_tracks(&tracks, vec![polled], &mut ledger, 1_000.0);
        assert_eq!(merged[0].last_update_ns, Some(200));
        assert_eq!(merged[0].capability_tier.as_deref(), Some("full_3d"));
        apply_live_track_update(&mut merged, &mut ledger, track("t1", 300), 2_000.0);
        assert_eq!(merged[0].last_update_ns, Some(300));
        assert_eq!(merged[0].capability_tier.as_deref(), Some("full_3d"));
    }

    #[test]
    fn recently_live_track_absent_from_poll_survives_until_retention() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = Vec::new();
        apply_live_track_update(&mut tracks, &mut ledger, provisional_track("live", 100), 0.0);
        let kept = merge_polled_tracks(&tracks, vec![track("db", 50)], &mut ledger, 3_000.0);
        let ids: Vec<&str> = kept.iter().map(|t| t.track_id.as_str()).collect();
        assert_eq!(ids, vec!["db", "live"]);
        let expired = merge_polled_tracks(
            &kept,
            vec![track("db", 50)],
            &mut ledger,
            LIVE_TRACK_POLL_ABSENCE_RETENTION_MS + 1.0,
        );
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].track_id, "db");
    }

    #[test]
    fn poll_only_tracks_absent_from_next_poll_are_dropped() {
        let mut ledger = LiveTrackLedger::default();
        let first = merge_polled_tracks(&[], vec![track("db", 50)], &mut ledger, 0.0);
        let second = merge_polled_tracks(&first, vec![], &mut ledger, 3_000.0);
        assert!(second.is_empty());
    }

    #[test]
    fn removed_track_is_not_resurrected_by_stale_poll() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = Vec::new();
        apply_live_track_update(&mut tracks, &mut ledger, track("t1", 100), 0.0);
        let removal = TrackRemovedEvent {
            track_id: "t1".to_string(),
            reason: Some("stale".to_string()),
            last_update_ns: Some(100),
        };
        apply_track_removed(&mut tracks, &mut ledger, &removal, 10.0);
        assert!(tracks.is_empty());
        let merged = merge_polled_tracks(&tracks, vec![track("t1", 100)], &mut ledger, 1_000.0);
        assert!(merged.is_empty());
        // Genuinely newer evidence brings it back.
        let merged = merge_polled_tracks(&merged, vec![track("t1", 500)], &mut ledger, 2_000.0);
        assert_eq!(merged.len(), 1);
    }

    #[test]
    fn retracted_track_stays_hidden_while_the_poll_keeps_serving_it() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = vec![];
        apply_live_track_update(&mut tracks, &mut ledger, provisional_track("t1", 100), 0.0);
        let removal = TrackRemovedEvent {
            track_id: "t1".to_string(),
            reason: Some("retracted".to_string()),
            last_update_ns: Some(100),
        };
        apply_track_removed(&mut tracks, &mut ledger, &removal, 0.0);
        let mut now_ms = 0.0;
        for update_ns in [200, 300, 400, 500, 600, 700] {
            now_ms += REMOVED_TRACK_TOMBSTONE_RETENTION_MS / 2.0;
            tracks = merge_polled_tracks(&tracks, vec![track("t1", update_ns)], &mut ledger, now_ms);
            assert!(tracks.is_empty());
        }
    }

    #[test]
    fn stale_live_update_after_removal_is_ignored_and_newer_one_republishes() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = vec![];
        apply_live_track_update(&mut tracks, &mut ledger, track("t1", 100), 0.0);
        let removal = TrackRemovedEvent {
            track_id: "t1".to_string(),
            reason: Some("dropped".to_string()),
            last_update_ns: None,
        };
        apply_track_removed(&mut tracks, &mut ledger, &removal, 0.0);
        assert!(!apply_live_track_update(&mut tracks, &mut ledger, track("t1", 90), 1.0));
        assert!(tracks.is_empty());
        assert!(apply_live_track_update(&mut tracks, &mut ledger, track("t1", 150), 2.0));
        assert_eq!(tracks.len(), 1);
    }

    /// Output of `build_track_update_event(..., provisional=True)`.
    const BACKEND_TRACK_UPDATE_JSON: &str = r#"{"type": "track_update", "event_type": "track_update", "track_id": "trk-9", "label": "Drone", "label_category": "aerial", "provisional": true, "confidence": 0.8, "tqi": 0.0, "status": "active", "track_kind": "acoustic", "position_m": [10.0, 20.0, 30.0], "position_geo": {"lat": 44.98, "lon": -93.25, "alt_m": 300.0}, "position_covariance_m2": null, "velocity_mps": [25.0, 0.0, 0.0], "first_seen_ns": 1, "last_update_ns": 1700000000500000000, "sensor_count": 4, "contributor_count": 0, "contributors": [], "server_time_ns": 5}"#;
    /// Output of `build_track_removed_event(reason=RETRACTED, ...)`.
    const BACKEND_TRACK_REMOVED_JSON: &str = r#"{"type": "track_removed", "event_type": "track_removed", "track_id": "trk-9", "reason": "retracted", "last_update_ns": 1700000000500000000, "server_time_ns": 6}"#;

    #[test]
    fn backend_track_update_event_decodes_as_flat_track() {
        let event: crate::state::LiveEvent = serde_json::from_str(BACKEND_TRACK_UPDATE_JSON).unwrap();
        let crate::state::LiveEvent::TrackUpdate(track) = event else {
            panic!("expected track_update");
        };
        assert_eq!(track.track_id, "trk-9");
        assert!(track.provisional);
        assert_eq!(track.label_category.as_deref(), Some("aerial"));
        assert_eq!(track.last_update_ns, Some(1_700_000_000_500_000_000));
        assert_eq!(track.sensor_count, Some(4));
        assert_eq!(track.position_geo.as_ref().map(|geo| geo.lon), Some(-93.25));
    }

    #[test]
    fn backend_track_removed_event_decodes() {
        let event: crate::state::LiveEvent = serde_json::from_str(BACKEND_TRACK_REMOVED_JSON).unwrap();
        let crate::state::LiveEvent::TrackRemoved(removed) = event else {
            panic!("expected track_removed");
        };
        assert_eq!(removed.track_id, "trk-9");
        assert_eq!(removed.reason.as_deref(), Some("retracted"));
        assert_eq!(removed.last_update_ns, Some(1_700_000_000_500_000_000));
    }

    #[test]
    fn rest_track_unknown_category_normalises_to_none_and_is_not_provisional() {
        let rest_track: Track = serde_json::from_value(serde_json::json!({
            "id": "trk-1",
            "first_seen_ns": 1,
            "last_seen_ns": 2,
            "position_m": [0.0, 0.0, 0.0],
            "label": "unknown",
            "label_category": "unknown",
            "update_count": 3,
            "status": "tentative",
        }))
        .unwrap();
        assert_eq!(rest_track.track_id, "trk-1");
        assert_eq!(rest_track.label_category, None);
        assert!(!rest_track.provisional);
        assert_eq!(rest_track.last_update_ns, Some(2));
    }

    #[test]
    fn out_of_order_live_update_is_ignored() {
        let mut ledger = LiveTrackLedger::default();
        let mut tracks = vec![];
        apply_live_track_update(&mut tracks, &mut ledger, track("t1", 200), 0.0);
        assert!(!apply_live_track_update(&mut tracks, &mut ledger, track("t1", 150), 1.0));
        assert_eq!(tracks[0].last_update_ns, Some(200));
    }
}

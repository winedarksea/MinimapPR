//! The periodic refresh of the shared `AppState` feeds. Each feed has its own loop,
//! so a slow one does not hold back the others. Every load goes through
//! `refresh_feed`, which records its outcome in `AppState::feed_health`.

use super::feed_records::{read_bird_entities, read_record, read_records};
use super::feed_request::{begin_request, fetch_feed_text, finish_request};
use super::live_feed_settings::{
    HANDLED_ALERT_LIST_LIMIT, NODE_LIST_LIMIT, OPEN_ALERT_LIST_LIMIT, POLL_INTERVAL_MS, TRACK_LIST_LIMIT,
};
use super::overlays::MapOverlay;
use super::transcript_feed::refresh_transcripts;
use crate::state::alert_feed::{replace_handled_alerts, replace_open_alerts};
use crate::state::alert_status_changes::OpenAlertSummary;
use crate::state::feed_health::FeedAnswer;
use crate::state::feeds::replace_feed;
use crate::state::track_live_merge::merge_polled_tracks;
use crate::state::{AppState, CopStatus, PolledFeed, Track, MAX_FEED_LEN};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use std::collections::HashSet;
use std::future::Future;
use wasm_bindgen_futures::spawn_local;

/// Load one feed. On failure the feed's data stays as it was. While a request of
/// the feed runs, this returns at once and that one is followed by another.
pub(super) async fn refresh_feed<T>(
    state: &AppState,
    feed: PolledFeed,
    url: &str,
    read: impl Fn(&str) -> Result<FeedAnswer<T>, String>,
    show: impl Fn(T),
) {
    if !begin_request(feed) {
        return;
    }
    loop {
        state.feed_health.record_load_started(feed);
        let outcome = fetch_feed_text(url).await.and_then(|text| read(&text));
        if let Err(reason) = &outcome {
            log::warn!("{feed:?} load failed: {reason}");
        }
        if let Some(data) = state.feed_health.record_outcome(feed, outcome, js_sys::Date::now()) {
            show(data);
        }
        if !finish_request(feed) {
            return;
        }
    }
}

/// Also called when a live event says a node changed.
pub async fn refresh_nodes(state: &AppState) {
    let url = format!("/api/v1/nodes?limit={NODE_LIST_LIMIT}");
    refresh_feed(state, PolledFeed::Nodes, &url, read_records, |nodes| state.nodes.set(nodes)).await;
}

/// Also called when a live event says an overlay changed.
pub async fn refresh_overlays(state: &AppState) {
    refresh_feed(state, PolledFeed::Overlays, "/api/v1/overlays", read_records, |overlays: Vec<MapOverlay>| {
        state.overlays.set(overlays);
    })
    .await;
}

/// Merge, not replace: a live track_update newer than this (already in-flight)
/// response must survive it.
fn show_polled_tracks(state: &AppState, polled_tracks: Vec<Track>) {
    let now_ms = js_sys::Date::now();
    state.tracks.update(|tracks| {
        let merged = state
            .track_live_ledger
            .try_update_value(|ledger| merge_polled_tracks(tracks, polled_tracks, ledger, now_ms));
        if let Some(merged) = merged {
            *tracks = merged;
        }
    });
}

async fn refresh_tracks(state: &AppState) {
    let url = format!("/api/v1/tracks?limit={TRACK_LIST_LIMIT}");
    refresh_feed(state, PolledFeed::Tracks, &url, read_records, |tracks| show_polled_tracks(state, tracks)).await;
}

async fn refresh_detections(state: &AppState) {
    let url = format!("/api/v1/detections?limit={MAX_FEED_LEN}");
    refresh_feed(state, PolledFeed::Detections, &url, read_records, |detections| {
        state.detections.update(|feed| replace_feed(feed, detections));
    })
    .await;
}

async fn refresh_omni_detection_summaries(state: &AppState) {
    let url = "/api/v1/nodes/omni-detection-summary";
    refresh_feed(state, PolledFeed::OmniDetectionSummaries, url, read_records, |summaries| {
        state.omni_detection_summaries.set(summaries);
    })
    .await;
}

async fn refresh_cop_status(state: &AppState) {
    refresh_feed(state, PolledFeed::CopStatus, "/api/v1/cop/status", read_record, |status: CopStatus| {
        let request_order =
            state.feed_health.of(PolledFeed::CopStatus).with_untracked(|health| health.answered_request_order);
        // Whether such an answer has the change already cannot be told: keep the number before it.
        let is_doubtful =
            state.alert_status_changes.with_untracked(|changes| changes.may_be_in_answer_asked_at(request_order));
        if !is_doubtful {
            state.open_alert_summary.set(Some(OpenAlertSummary { total: status.open_alerts as usize, request_order }));
        }
        state.cop_status.set(Some(status));
    })
    .await;
}

async fn refresh_fusion_status(state: &AppState) {
    refresh_feed(state, PolledFeed::FusionStatus, "/api/v1/fusion/status", read_record, |status| {
        state.fusion_status.set(Some(status));
    })
    .await;
}

/// Alerts that were handled here after the shown answer of `feed` was asked for.
fn alerts_changed_since_request(state: &AppState, feed: PolledFeed) -> HashSet<String> {
    let request_order = state.feed_health.of(feed).with_untracked(|health| health.answered_request_order);
    state.alert_status_changes.with_untracked(|changes| changes.ids_changed_after(request_order))
}

/// Asked for by status: among newer handled alerts an old open one would not be listed.
async fn refresh_open_alerts(state: &AppState) {
    let url = format!("/api/v1/alerts?status=sent&status=action_failed&limit={OPEN_ALERT_LIST_LIMIT}");
    refresh_feed(state, PolledFeed::Alerts, &url, read_records, |alerts| {
        let changed_ids = alerts_changed_since_request(state, PolledFeed::Alerts);
        state.alerts.update(|feed| replace_open_alerts(feed, alerts, &changed_ids));
    })
    .await;
}

async fn refresh_handled_alerts(state: &AppState) {
    let url = format!("/api/v1/alerts?status=acknowledged&status=dismissed&limit={HANDLED_ALERT_LIST_LIMIT}");
    refresh_feed(state, PolledFeed::HandledAlerts, &url, read_records, |alerts| {
        let changed_ids = alerts_changed_since_request(state, PolledFeed::HandledAlerts);
        state.alerts.update(|feed| replace_handled_alerts(feed, alerts, &changed_ids));
    })
    .await;
}

/// Later changes arrive as live events.
async fn load_config_once(state: &AppState) {
    if state.config.with_untracked(Option::is_none) {
        refresh_feed(state, PolledFeed::Config, "/api/v1/config", read_record, |config| {
            state.config.set(Some(config));
        })
        .await;
    }
}

/// Also called after a zone was saved or deleted here.
pub async fn refresh_zones(state: &AppState) {
    refresh_feed(state, PolledFeed::Zones, "/api/v1/zones", read_records, |zones| state.zones.set(zones)).await;
}

async fn refresh_zone_occupancy(state: &AppState) {
    refresh_feed(state, PolledFeed::ZoneOccupancy, "/api/v1/zones/occupancy", read_records, |occupancy| {
        state.zone_occupancy.set(occupancy);
    })
    .await;
}

async fn refresh_bird_entities(state: &AppState) {
    refresh_feed(state, PolledFeed::BirdEntities, "/api/v1/entities", read_bird_entities, |(enabled, birds)| {
        state.bird_entities_enabled.set(enabled);
        state.bird_entities.set(birds);
    })
    .await;
}

/// `refresh` again and again, each time a pause after the last answer or timeout.
fn keep_refreshing<Refresh: Future<Output = ()> + 'static>(
    state: &AppState,
    refresh: impl Fn(AppState) -> Refresh + 'static,
) {
    let state = state.clone();
    spawn_local(async move {
        loop {
            refresh(state.clone()).await;
            TimeoutFuture::new(POLL_INTERVAL_MS).await;
        }
    });
}

pub fn start_polling(state: AppState) {
    keep_refreshing(&state, |state| async move { refresh_nodes(&state).await });
    keep_refreshing(&state, |state| async move { refresh_tracks(&state).await });
    keep_refreshing(&state, |state| async move { refresh_detections(&state).await });
    keep_refreshing(&state, |state| async move { refresh_omni_detection_summaries(&state).await });
    keep_refreshing(&state, |state| async move { refresh_cop_status(&state).await });
    keep_refreshing(&state, |state| async move { refresh_fusion_status(&state).await });
    keep_refreshing(&state, |state| async move { refresh_open_alerts(&state).await });
    keep_refreshing(&state, |state| async move { refresh_handled_alerts(&state).await });
    keep_refreshing(&state, |state| async move { load_config_once(&state).await });
    keep_refreshing(&state, |state| async move { refresh_zones(&state).await });
    keep_refreshing(&state, |state| async move { refresh_overlays(&state).await });
    keep_refreshing(&state, |state| async move { refresh_zone_occupancy(&state).await });
    keep_refreshing(&state, |state| async move { refresh_bird_entities(&state).await });
    keep_refreshing(&state, |state| async move { refresh_transcripts(&state).await });
    keep_refreshing(&state, |state| async move {
        state.live_heatmap_refresh_tick.update(|tick| *tick = tick.wrapping_add(1));
    });
}

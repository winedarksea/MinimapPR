//! The periodic refresh of the shared `AppState` feeds. Every load goes through
//! `refresh_feed`, which records its outcome in `AppState::feed_health`.

use super::fetch_json;
use super::overlays::MapOverlay;
use super::transcript_feed::refresh_transcript_history;
use crate::state::entities::BirdEntityListResponse;
use crate::state::feeds::replace_feed;
use crate::state::track_live_merge::merge_polled_tracks;
use crate::state::{
    Alert, AppState, ConfigSnapshot, CopStatus, Detection, FusionStatus, NodeOmniDetectionSummary, NodeStatus,
    PolledFeed, Track, ZoneOccupancyState, ZoneSpec,
};
use futures::StreamExt;
use gloo_timers::future::IntervalStream;
use leptos::prelude::*;
use serde::de::DeserializeOwned;
use wasm_bindgen_futures::spawn_local;

const POLL_INTERVAL_MS: u32 = 3_000;

/// Load one feed. On failure the feed's data stays as it was.
pub(super) async fn refresh_feed<T: DeserializeOwned>(
    state: &AppState,
    feed: PolledFeed,
    url: &str,
    show: impl FnOnce(T),
) {
    state.feed_health.record_load_started(feed);
    let outcome = fetch_json::<T>(url).await;
    if let Err(reason) = &outcome {
        log::warn!("{feed:?} load failed: {reason}");
    }
    if let Some(data) = state.feed_health.record_outcome(feed, outcome, js_sys::Date::now()) {
        show(data);
    }
}

/// Also called when a live event says a node changed.
pub async fn refresh_nodes(state: &AppState) {
    refresh_feed(state, PolledFeed::Nodes, "/api/v1/nodes?limit=64", |nodes: Vec<NodeStatus>| {
        state.nodes.set(nodes);
    })
    .await;
}

/// Also called when a live event says an overlay changed.
pub async fn refresh_overlays(state: &AppState) {
    refresh_feed(state, PolledFeed::Overlays, "/api/v1/overlays", |overlays: Vec<MapOverlay>| {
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

async fn poll_once(state: AppState) {
    refresh_nodes(&state).await;
    refresh_feed(&state, PolledFeed::Tracks, "/api/v1/tracks?limit=100", |tracks: Vec<Track>| {
        show_polled_tracks(&state, tracks);
    })
    .await;
    refresh_feed(&state, PolledFeed::Detections, "/api/v1/detections?limit=50", |detections: Vec<Detection>| {
        state.detections.update(|feed| replace_feed(feed, detections));
    })
    .await;
    refresh_feed(
        &state,
        PolledFeed::OmniDetectionSummaries,
        "/api/v1/nodes/omni-detection-summary",
        |summaries: Vec<NodeOmniDetectionSummary>| state.omni_detection_summaries.set(summaries),
    )
    .await;
    refresh_feed(&state, PolledFeed::CopStatus, "/api/v1/cop/status", |status: CopStatus| {
        state.cop_status.set(Some(status));
    })
    .await;
    refresh_feed(&state, PolledFeed::FusionStatus, "/api/v1/fusion/status", |status: FusionStatus| {
        state.fusion_status.set(Some(status));
    })
    .await;
    refresh_feed(&state, PolledFeed::Alerts, "/api/v1/alerts?limit=50", |alerts: Vec<Alert>| {
        state.alerts.update(|feed| replace_feed(feed, alerts));
    })
    .await;
    if state.config.get_untracked().is_none() {
        refresh_feed(&state, PolledFeed::Config, "/api/v1/config", |config: ConfigSnapshot| {
            state.config.set(Some(config));
        })
        .await;
    }
    refresh_feed(&state, PolledFeed::Zones, "/api/v1/zones", |zones: Vec<ZoneSpec>| {
        state.zones.set(zones);
    })
    .await;
    refresh_overlays(&state).await;
    refresh_feed(
        &state,
        PolledFeed::ZoneOccupancy,
        "/api/v1/zones/occupancy",
        |occupancy: Vec<ZoneOccupancyState>| state.zone_occupancy.set(occupancy),
    )
    .await;
    refresh_feed(&state, PolledFeed::BirdEntities, "/api/v1/entities", |listing: BirdEntityListResponse| {
        state.bird_entities_enabled.set(listing.enabled);
        state.bird_entities.set(listing.entities);
    })
    .await;
    state
        .live_heatmap_refresh_tick
        .update(|tick| *tick = tick.wrapping_add(1));
}

pub fn start_polling(state: AppState) {
    spawn_local(async move {
        refresh_transcript_history(&state).await;
        poll_once(state.clone()).await;
        let mut interval = IntervalStream::new(POLL_INTERVAL_MS);
        while interval.next().await.is_some() {
            // Live events carry on from the history, so it is loaded once; a failed
            // load is tried again, or its feed would stay "failed" for good.
            let history_is_missing = state
                .feed_health
                .of(PolledFeed::Transcripts)
                .with_untracked(|health| health.last_success_ms.is_none());
            if history_is_missing {
                refresh_transcript_history(&state).await;
            }
            poll_once(state.clone()).await;
        }
    });
}

//! The periodic refresh of the shared `AppState` feeds.

use super::fetch_json;
use super::overlays::MapOverlay;
use super::transcript_feed::fetch_transcript_history;
use crate::state::track_live_merge::merge_polled_tracks;
use crate::state::{
    Alert, AppState, CopStatus, Detection, FusionStatus, NodeOmniDetectionSummary, NodeStatus,
    Track, ZoneOccupancyState, ZoneSpec, MAX_FEED_LEN,
};
use futures::StreamExt;
use gloo_timers::future::IntervalStream;
use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

async fn poll_once(state: AppState) {
    if let Some(nodes) = fetch_json::<Vec<NodeStatus>>("/api/v1/nodes?limit=64").await {
        state.nodes.set(nodes);
    }
    if let Some(polled_tracks) = fetch_json::<Vec<Track>>("/api/v1/tracks?limit=100").await {
        // Merge, not replace: a live track_update newer than this (already
        // in-flight) response must survive it.
        let now_ms = js_sys::Date::now();
        state.tracks.update(|tracks| {
            let merged = state.track_live_ledger.try_update_value(|ledger| {
                merge_polled_tracks(tracks, polled_tracks, ledger, now_ms)
            });
            if let Some(merged) = merged {
                *tracks = merged;
            }
        });
    }
    if let Some(dets) = fetch_json::<Vec<Detection>>("/api/v1/detections?limit=50").await {
        state.detections.update(|d| {
            d.clear();
            for det in dets {
                d.push_back(det);
            }
            while d.len() > MAX_FEED_LEN {
                d.pop_front();
            }
        });
    }
    if let Some(summaries) =
        fetch_json::<Vec<NodeOmniDetectionSummary>>("/api/v1/nodes/omni-detection-summary").await
    {
        state.omni_detection_summaries.set(summaries);
    }
    if let Some(cop) = fetch_json::<CopStatus>("/api/v1/cop/status").await {
        state.cop_status.set(Some(cop));
    }
    if let Some(fusion) = fetch_json::<FusionStatus>("/api/v1/fusion/status").await {
        state.fusion_status.set(Some(fusion));
    }
    if let Some(als) = fetch_json::<Vec<Alert>>("/api/v1/alerts?limit=50").await {
        state.alerts.update(|a| {
            a.clear();
            for alert in als {
                a.push_back(alert);
            }
            while a.len() > MAX_FEED_LEN {
                a.pop_front();
            }
        });
    }
    if state.config.get_untracked().is_none() {
        if let Some(cfg) = fetch_json("/api/v1/config").await {
            state.config.set(Some(cfg));
        }
    }
    if let Some(zones) = fetch_json::<Vec<ZoneSpec>>("/api/v1/zones").await {
        state.zones.set(zones);
    }
    if let Some(overlays) = fetch_json::<Vec<MapOverlay>>("/api/v1/overlays").await {
        state.overlays.set(overlays);
    }
    if let Some(occupancy) = fetch_json::<Vec<ZoneOccupancyState>>("/api/v1/zones/occupancy").await
    {
        state.zone_occupancy.set(occupancy);
    }
    if let Some(listing) =
        fetch_json::<crate::state::entities::BirdEntityListResponse>("/api/v1/entities").await
    {
        state.bird_entities_enabled.set(listing.enabled);
        state.bird_entities.set(listing.entities);
    }
    state
        .live_heatmap_refresh_tick
        .update(|tick| *tick = tick.wrapping_add(1));
}

pub fn start_polling(state: AppState) {
    let s = state.clone();
    spawn_local(async move {
        fetch_transcript_history(&s).await;
        poll_once(s.clone()).await;
        let mut interval = IntervalStream::new(3_000);
        while interval.next().await.is_some() {
            poll_once(s.clone()).await;
        }
    });
}

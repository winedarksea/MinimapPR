//! Warnings on the live map, below the status ribbon. Absent while all is well.

use crate::live_status::detection_state::DetectionState;
use crate::live_status::warnings::{map_warnings, MapWarning, WarningKind, WATCHED_FEEDS};
use crate::panels::live_clock::ticking_now_ms;
use crate::state::AppState;
use leptos::prelude::*;

#[component]
pub fn MapWarningBanner() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (fusion_status, feed_health) = (state.fusion_status, state.feed_health);
    let now_ms = ticking_now_ms();
    let warnings = Memo::new(move |_| {
        let feeds = WATCHED_FEEDS.map(|feed| (feed, feed_health.of(feed).get()));
        let detection = fusion_status.with(|status| status.as_ref().map(DetectionState::of));
        map_warnings(&feeds, detection.as_ref(), now_ms.get())
    });
    let kinds = Memo::new(move |_| warnings.with(|warnings| warnings.iter().map(|warning| warning.kind).collect::<Vec<_>>()));

    view! {
        // Always there: a screen reader announces only what changes inside a known region.
        <div class="map-warnings" role="status" aria-label="Warnings">
            <For each=move || kinds.get() key=|kind| *kind children=move |kind| view! { <WarningLine kind warnings /> } />
        </div>
    }
}

/// The headline stays while the detail, with its growing ages, changes; only the
/// headline is announced.
#[component]
fn WarningLine(kind: WarningKind, warnings: Memo<Vec<MapWarning>>) -> impl IntoView {
    let detail = Memo::new(move |_| {
        warnings.with(|warnings| {
            warnings.iter().find(|warning| warning.kind == kind).map(|warning| warning.detail.clone())
        })
    });
    let tone = kind.tone();
    view! {
        <div class=format!("map-warning {}", tone.class())>
            <span class="material-symbols-rounded map-warning-icon" aria-hidden="true">{tone.problem_icon()}</span>
            <div class="map-warning-text">
                <strong>{kind.headline()}</strong>
                <span class="map-warning-detail" aria-live="off">{move || detail.get()}</span>
            </div>
        </div>
    }
}

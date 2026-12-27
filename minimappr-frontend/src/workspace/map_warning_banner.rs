//! Warnings on the live map, below the status ribbon. Absent while all is well.

use crate::live_status::detection_state::detection_state_memo;
use crate::live_status::node_counts::NodeCounts;
use crate::live_status::warnings::{map_warnings, MapWarning, WarningKind, WATCHED_FEEDS};
use crate::panels::live_clock::ticking_now_ms;
use crate::state::{AppState, PolledFeed};
use crate::workspace::warnings_out_of_view::{element_name, use_warnings_out_of_view};
use leptos::prelude::*;

#[component]
pub fn MapWarningBanner() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (nodes, feed_health) = (state.nodes, state.feed_health);
    let now_ms = ticking_now_ms();
    let detection = detection_state_memo(&state, now_ms);
    let warnings = Memo::new(move |_| {
        let feeds = WATCHED_FEEDS.map(|feed| (feed, feed_health.of(feed).get()));
        let nodes_have_loaded = feed_health.of(PolledFeed::Nodes).with(|health| health.last_success_ms.is_some());
        let node_counts = nodes_have_loaded.then(|| nodes.with(|nodes| NodeCounts::of(nodes)));
        detection.with(|detection| map_warnings(&feeds, detection.as_ref(), node_counts, now_ms.get()))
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
    let line = NodeRef::<leptos::html::Div>::new();
    use_warnings_out_of_view().watch(kind, line);
    view! {
        <div class=format!("map-warning {}", tone.class()) data-warning=element_name(kind) node_ref=line>
            <span class="material-symbols-rounded map-warning-icon" aria-hidden="true">{tone.problem_icon()}</span>
            <div class="map-warning-text">
                <strong>{kind.headline()}</strong>
                <span class="map-warning-detail" aria-live="off">{move || detail.get()}</span>
            </div>
        </div>
    }
}

use crate::api::aim_ptz_node_at_track;
use crate::audio::track_actions::TrackAudioActions;
use crate::camera_movements::use_camera_movements;
use crate::event_text::{age_class, age_text, id_score_text, location_confidence_text, location_evidence_text};
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{row_record_memo, LiveRow};
use crate::panels::ptz_view::PtzLiveView;
use crate::panels::row_focus::keep_focus_while_rows_move;
use crate::state::{AppState, CopItemKind, Track};
use crate::ui::{short_id, track_status_chip_class, track_status_label};
use leptos::prelude::*;
use leptos::task::spawn_local;

const STALE_AFTER_SECONDS: f64 = 30.0;
const LOST_AFTER_SECONDS: f64 = 120.0;
const TRACK_QUALITY_BAR_WIDTH_PX: f64 = 40.0;
const BLUETOOTH_TRACK_KIND: &str = "ble";

/// (track_id, node_id) of the track shown by a live camera view.
type ActiveLiveView = RwSignal<Option<(String, String)>>;

/// An acoustic track carries the ID score of its best call. A Bluetooth track has
/// no species: its number says how well the receivers agree on the place.
pub fn track_score_text(track: &Track) -> String {
    match track.track_kind.as_deref() {
        Some(BLUETOOTH_TRACK_KIND) => location_confidence_text(track.confidence),
        _ => id_score_text(track.confidence),
    }
}

fn track_name(track: &Track) -> String {
    track.label.clone().unwrap_or_else(|| format!("Track {}", short_id(&track.track_id, 8)))
}

#[component]
pub fn TracksPane() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let tracks = state.tracks;
    // Only one live view is shown at a time to keep the sidebar compact.
    let active_live_view: ActiveLiveView = RwSignal::new(None);
    // A Memo, so re-aiming at the same track keeps the running view.
    let shown_live_view = Memo::new(move |_| active_live_view.get());
    let now_ms = ticking_now_ms();

    view! {
        <div class="tab-pane">
            // Above the list, so the view goes on when its track leaves or its row closes.
            {move || shown_live_view.get().map(|(track_id, node_id)| view! {
                <PtzLiveView
                    node_id=node_id
                    track_id=Some(track_id)
                    on_close=move |_: ()| active_live_view.set(None)
                />
            })}
            <Show
                when=move || tracks.with(|tracks| !tracks.is_empty())
                fallback=|| view! { <div class="empty-state">"No active tracks"</div> }
            >
                <ul class="compact-list track-list">
                    <For
                        each=move || {
                            keep_focus_while_rows_move();
                            tracks.get()
                        }
                        key=|track| track.track_id.clone()
                        children=move |track| view! { <TrackRow track now_ms active_live_view /> }
                    />
                </ul>
            </Show>
        </div>
    }
}

#[component]
fn TrackRow(track: Track, now_ms: ReadSignal<f64>, active_live_view: ActiveLiveView) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let tracks = state.tracks;
    let track_id = track.track_id.clone();
    let record = {
        let track_id = track_id.clone();
        row_record_memo(track, move || {
            tracks.with(|tracks| tracks.iter().find(|track| track.track_id == track_id).cloned())
        })
    };
    let update_age_class = Memo::new(move |_| {
        age_class(record.with(|track| track.last_update_ns), now_ms.get(), STALE_AFTER_SECONDS, LOST_AFTER_SECONDS)
    });
    // Where the map draws the track's marker.
    let map_anchor =
        Memo::new(move |_| record.with(|track| track.position_geo.as_ref().map(|geo| (geo.lat, geo.lon))));

    view! {
        <LiveRow
            kind=CopItemKind::Track
            id=track_id
            is_dimmed=Signal::derive(move || update_age_class.get() == "age-lost")
            map_anchor=map_anchor
            summary=move || track_summary(record, now_ms, update_age_class)
            body=move || view! { <TrackRowActions record active_live_view /> }
        />
    }
}

fn track_summary(
    record: Memo<Track>,
    now_ms: ReadSignal<f64>,
    update_age_class: Memo<&'static str>,
) -> impl IntoView {
    let quality = move || record.with(|track| track.tqi.unwrap_or(0.0));
    let name = move || record.with(track_name);
    view! {
        <span class=move || track_status_chip_class(record.with(|track| track.status.clone()).as_deref())>
            {move || track_status_label(record.with(|track| track.status.clone()).as_deref())}
        </span>
        <span class="live-row-text">
            <span class="live-row-line">
                <span class="row-label">{name}</span>
                <span class=move || update_age_class.get()>
                    {move || age_text(record.with(|track| track.last_update_ns), now_ms.get())}
                </span>
            </span>
            <span class="live-row-line live-row-facts">
                <span>{move || record.with(track_score_text)}</span>
                <span>{move || location_evidence_text(record.with(Track::location_evidence))}</span>
                <span
                    class="tqi-bar"
                    style:width=move || format!("{:.0}px", quality() * TRACK_QUALITY_BAR_WIDTH_PX)
                    title=move || format!("Track quality {:.0}%", quality() * 100.0)
                ></span>
            </span>
        </span>
        <span class="row-chevron" aria-hidden="true">"▾"</span>
    }
}

#[component]
fn TrackRowActions(record: Memo<Track>, active_live_view: ActiveLiveView) -> impl IntoView {
    let track_id = record.with_untracked(|track| track.track_id.clone());
    view! {
        <div class="compact-detail live-row-actions">
            <TrackAudioActions track_id=track_id.clone() />
            <TrackCameraControls record active_live_view />
        </div>
    }
}

/// Absent unless a camera-capable node is registered.
#[component]
fn TrackCameraControls(record: Memo<Track>, active_live_view: ActiveLiveView) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let cameras = use_camera_movements();
    let track_id = record.with_untracked(|track| track.track_id.clone());
    let aim_error: RwSignal<Option<String>> = RwSignal::new(None);
    // Only the id: `ptz_nodes` changes on every camera status update.
    let first_ptz_node_id =
        Memo::new(move |_| state.ptz_nodes.with(|nodes| nodes.first().map(|node| node.node_id.clone())));

    move || {
        let node_id = first_ptz_node_id.get()?;
        let (shown_track_id, aimed_track_id) = (track_id.clone(), track_id.clone());
        let is_live = move || {
            active_live_view.with(|shown| shown.as_ref().is_some_and(|(track_id, _)| *track_id == shown_track_id))
        };
        let aim_camera = move |_| {
            let (track_id, node_id) = (aimed_track_id.clone(), node_id.clone());
            let text = format!("Aim at {}", record.with_untracked(track_name));
            aim_error.set(None);
            spawn_local(async move {
                // The row, or the whole page, may be gone by the time of the answer.
                let tell = move |reason| aim_error.try_set(Some(reason)).is_none();
                let request = aim_ptz_node_at_track(&node_id, &track_id);
                if cameras.request_move(&node_id, &text, request, tell).await {
                    active_live_view.try_set(Some((track_id, node_id)));
                }
            });
        };
        Some(view! {
            <button class="btn-sm" title="Aim camera at this track" on:click=aim_camera>
                {move || if is_live() { "🎥 Re-aim camera" } else { "🎥 Aim camera" }}
            </button>
            {move || aim_error.get().map(|error| view! { <span class="daily-error">{error}</span> })}
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(fields: serde_json::Value) -> Track {
        serde_json::from_value(fields).unwrap()
    }

    #[test]
    fn a_bluetooth_track_has_no_id_score() {
        let score = |kind: &str| track_score_text(&track(serde_json::json!({"id": "t", "confidence": 0.7, "track_kind": kind})));
        assert_eq!(score("acoustic"), "ID score 70%");
        assert_eq!(score("ble"), "Location confidence 70%");
    }
}

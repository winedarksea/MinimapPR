use crate::api::aim_ptz_node_at_track;
use crate::event_text::{
    age_class, age_text, id_score_text, located_coordinates_text, location_confidence_text, location_evidence_text,
};
use crate::panels::contributors::CompactContributorChips;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{row_record_memo, CenterOnMapButton, LiveRow};
use crate::panels::ptz_view::PtzLiveView;
use crate::state::{AppState, CopItemKind, Track};
use crate::ui::{short_id, track_status_chip_class, track_status_label};
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;
use web_sys::{HtmlAudioElement, Window};

const STALE_AFTER_SECONDS: f64 = 30.0;
const LOST_AFTER_SECONDS: f64 = 120.0;
const TRACK_QUALITY_BAR_WIDTH_PX: f64 = 40.0;
const BLUETOOTH_TRACK_KIND: &str = "ble";

/// (track_id, node_id) of the track shown by a live camera view.
type ActiveLiveView = RwSignal<Option<(String, String)>>;

fn audio_element() -> Option<HtmlAudioElement> {
    web_sys::window()?
        .document()?
        .get_element_by_id("audio-player")?
        .dyn_into::<HtmlAudioElement>()
        .ok()
}

fn play_track_audio(track_id: &str) {
    let url = format!(
        "/api/v1/tracks/{}/audio",
        js_sys::encode_uri_component(track_id),
    );
    if let Some(audio) = audio_element() {
        audio.set_src(&url);
        let _ = audio.play();
    }
}

fn trigger_track_download(track_id: &str) {
    let url = format!(
        "/api/v1/tracks/{}/audio?download=true",
        js_sys::encode_uri_component(track_id),
    );
    let window: Option<Window> = web_sys::window();
    if let Some(win) = window {
        let _ = win.open_with_url(&url);
    }
}

/// An acoustic track carries the ID score of its best call. A Bluetooth track has
/// no species: its number says how well the receivers agree on the place.
fn track_score_text(track: &Track) -> String {
    match track.track_kind.as_deref() {
        Some(BLUETOOTH_TRACK_KIND) => location_confidence_text(track.confidence),
        _ => id_score_text(track.confidence),
    }
}

fn track_location_text(track: &Track) -> String {
    let evidence = track.location_evidence();
    located_coordinates_text(evidence, track.position_geo.as_ref())
        .unwrap_or_else(|| location_evidence_text(evidence).to_string())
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
                <ul class="compact-list">
                    <For
                        each=move || tracks.get()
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
            body=move || view! { <TrackRowBody record map_anchor=map_anchor active_live_view /> }
        />
    }
}

fn track_summary(
    record: Memo<Track>,
    now_ms: ReadSignal<f64>,
    update_age_class: Memo<&'static str>,
) -> impl IntoView {
    let quality = move || record.with(|track| track.tqi.unwrap_or(0.0));
    let name = move || {
        record.with(|track| track.label.clone().unwrap_or_else(|| format!("Track {}", short_id(&track.track_id, 8))))
    };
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
fn TrackRowBody(
    record: Memo<Track>,
    #[prop(into)] map_anchor: Signal<Option<(f64, f64)>>,
    active_live_view: ActiveLiveView,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let audio_drawer_open = state.audio_drawer_open;
    let audio_drawer_detection_id = state.audio_drawer_detection_id;
    let audio_drawer_track_id = state.audio_drawer_track_id;
    let track_id = record.with_untracked(|track| track.track_id.clone());
    let (play_id, download_id, analyze_id) = (track_id.clone(), track_id.clone(), track_id.clone());
    let heard_by = Memo::new(move |_| {
        record.with(|track| (track.contributors.clone(), track.contributor_count.max(track.contributors.len() as u32)))
    });

    view! {
        <dl class="compact-detail">
            <dt>"Location"</dt>
            <dd>
                <div class="compact-detail-actions">
                    <span>{move || record.with(track_location_text)}</span>
                    <CenterOnMapButton map_anchor title="Center map on track" />
                </div>
            </dd>

            <dt>"Heard by"</dt>
            <dd>
                {move || {
                    let (contributors, count) = heard_by.get();
                    view! {
                        <div class="compact-detail-actions">
                            <CompactContributorChips contributors fallback_node_id=None />
                            {(count > 0).then(|| view! {
                                <span class="track-contributor-count">{format!("{count} nodes")}</span>
                            })}
                        </div>
                    }
                }}
            </dd>

            <dt>"Audio"</dt>
            <dd>
                <div class="compact-detail-actions">
                    <button class="play-btn" title="Play" on:click=move |_| play_track_audio(&play_id)>
                        "▶"
                    </button>
                    <button class="btn-sm" title="Download" on:click=move |_| trigger_track_download(&download_id)>
                        "↓ Download"
                    </button>
                    <button
                        class="btn-sm"
                        title="Analyze latest track audio"
                        on:click=move |_| {
                            audio_drawer_detection_id.set(None);
                            audio_drawer_track_id.set(Some(analyze_id.clone()));
                            audio_drawer_open.set(true);
                        }
                    >
                        "Analyze"
                    </button>
                </div>
            </dd>

            <TrackCameraControls track_id active_live_view />
        </dl>
    }
}

/// Absent unless a camera-capable node is registered.
#[component]
fn TrackCameraControls(track_id: String, active_live_view: ActiveLiveView) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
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
            aim_error.set(None);
            spawn_local(async move {
                match aim_ptz_node_at_track(&node_id, &track_id).await {
                    Ok(()) => active_live_view.set(Some((track_id, node_id))),
                    // The row may have closed meanwhile; then nobody reads it.
                    Err(error) => {
                        let _ = aim_error.try_set(Some(error));
                    }
                }
            });
        };
        Some(view! {
            <dt>"Camera"</dt>
            <dd>
                <div class="compact-detail-actions">
                    <button class="btn-sm" title="Aim camera at this track" on:click=aim_camera>
                        {move || if is_live() { "🎥 Re-aim camera" } else { "🎥 Aim camera" }}
                    </button>
                    {move || aim_error.get().map(|error| view! { <span class="daily-error">{error}</span> })}
                </div>
            </dd>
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

    #[test]
    fn only_a_located_track_shows_coordinates() {
        let location = |tier: Option<&str>| {
            track_location_text(&track(serde_json::json!({
                "id": "t", "capability_tier": tier, "position_geo": {"lat": 40.0, "lon": -88.0, "alt_m": null},
            })))
        };
        assert_eq!(location(Some("full_3d")), "40.00000, -88.00000");
        assert_eq!(location(Some("classification_only")), "Heard nearby");
        assert_eq!(location(None), "Location not recorded");
    }
}

use crate::audio::detection_actions::DetectionAudioActions;
use crate::audio::similar_detections::{SimilarDetections, SimilarDetectionsByEventId};
use crate::event_text::{
    age_class, age_text, detection_location_text, id_score_text, location_confidence_text, location_evidence_text,
    percent_text, report_delay_notice,
};
use crate::layers::cop_highlight::detection_map_anchor;
use crate::panels::contributors::CompactContributorChips;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{row_record_memo, CenterOnMapButton, LiveRow};
use crate::state::{AppState, CopItemKind, Detection, LocationEvidence, MAX_FEED_LEN};
use crate::ui::short_id;
use leptos::prelude::*;

const STALE_AFTER_SECONDS: f64 = 30.0;
const LOST_AFTER_SECONDS: f64 = 300.0;

/// What the list leaves out. The floor is the server's (`detection_min_confidence`);
/// it does not apply to live events, so a fainter call may show until the next poll.
fn list_scope_text(min_id_score: Option<f64>) -> String {
    let left_out = match min_id_score {
        None => "The lowest ID score it lists has not loaded.".to_string(),
        Some(score) if score <= 0.0 => "No lowest ID score is set.".to_string(),
        Some(score) => format!(
            "Leaves out calls with an ID score below {}; a new one may show briefly.",
            percent_text(score)
        ),
    };
    format!("Newest {MAX_FEED_LEN} calls at most, reviewed or not. {left_out}")
}

#[component]
pub fn DetectionsPane() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let detections = state.detections;
    let config = state.config;
    let similar_results = SimilarDetectionsByEventId::new();
    let now_ms = ticking_now_ms();
    let min_id_score = Memo::new(move |_| config.with(|config| config.as_ref().map(|config| config.detection_min_confidence)));
    Effect::new(move |_| {
        detections.with(|calls| similar_results.retain_event_ids(calls.iter().map(|call| call.event_id.as_str())));
    });

    view! {
        <div class="tab-pane">
            <p class="list-scope-note" role="note" aria-label="What this list shows">
                {move || list_scope_text(min_id_score.get())}
            </p>
            <Show
                when=move || detections.with(|calls| !calls.is_empty())
                fallback=|| view! { <div class="empty-state">"No recent detections"</div> }
            >
                <ul class="compact-list">
                    <For
                        each=move || detections.get()
                        key=|detection| detection.event_id.clone()
                        children=move |detection| view! { <DetectionRow detection now_ms similar_results /> }
                    />
                </ul>
            </Show>
        </div>
    }
}

#[component]
fn DetectionRow(
    detection: Detection,
    now_ms: ReadSignal<f64>,
    similar_results: SimilarDetectionsByEventId,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let detections = state.detections;
    let nodes = state.nodes;
    let event_id = detection.event_id.clone();
    let call = {
        let event_id = event_id.clone();
        row_record_memo(detection, move || {
            detections.with(|calls| calls.iter().find(|call| call.event_id == event_id).cloned())
        })
    };
    let map_anchor = Memo::new(move |_| call.with(|call| nodes.with(|nodes| detection_map_anchor(call, nodes))));

    view! {
        <LiveRow
            kind=CopItemKind::Detection
            id=event_id
            is_dimmed=false
            map_anchor=map_anchor
            summary=move || detection_summary(call, now_ms)
            body=move || detection_body(call, map_anchor.into(), similar_results)
        />
    }
}

fn detection_summary(call: Memo<Detection>, now_ms: ReadSignal<f64>) -> impl IntoView {
    let heard_ns = move || call.with(|call| call.sound_time_ns);
    let heard_class = move || age_class(heard_ns(), now_ms.get(), STALE_AFTER_SECONDS, LOST_AFTER_SECONDS);
    view! {
        <span class=move || format!("row-status-dot {}", heard_class()) aria-hidden="true"></span>
        <span class="live-row-text">
            <span class="live-row-line">
                <span class="row-label">
                    {move || call.with(|call| call.label.clone()).unwrap_or_else(|| "No label".to_string())}
                </span>
                <span class=heard_class>{move || age_text(heard_ns(), now_ms.get())}</span>
            </span>
            <span class="live-row-line live-row-facts">
                <span>{move || id_score_text(call.with(|call| call.label_confidence))}</span>
                <span>{move || location_evidence_text(call.with(Detection::location_evidence))}</span>
            </span>
            {move || call
                .with(|call| report_delay_notice(call.sound_time_ns, call.report_time_ns))
                .map(|notice| view! { <span class="live-row-delay">{notice}</span> })}
        </span>
        <span class="row-chevron" aria-hidden="true">"▾"</span>
    }
}

fn detection_body(
    call: Memo<Detection>,
    map_anchor: Signal<Option<(f64, f64)>>,
    similar_results: SimilarDetectionsByEventId,
) -> impl IntoView {
    // Memos, so that a change elsewhere in the record leaves the buttons and their focus alone.
    let has_audio = Memo::new(move |_| call.with(|call| call.has_audio.unwrap_or(false) || call.snippet_path.is_some()));
    let heard_by = Memo::new(move |_| call.with(|call| (call.contributors.clone(), call.node_id.clone())));
    let event_id = call.with_untracked(|call| call.event_id.clone());
    view! {
        <dl class="compact-detail">
            <dt>"Location"</dt>
            <dd>
                <div class="compact-detail-actions">
                    <span>{move || call.with(detection_location_text)}</span>
                    <CenterOnMapButton map_anchor title="Center the map on where this was, or on what heard it" />
                </div>
                // A call that was only heard has no location to be confident of.
                {move || call
                    .with(|call| {
                        matches!(call.location_evidence(), LocationEvidence::Located | LocationEvidence::DirectionOnly)
                            .then(|| location_confidence_text(call.confidence))
                    })
                    .map(|text| view! { <div class="live-row-facts">{text}</div> })}
            </dd>

            <dt>"Heard by"</dt>
            <dd>
                {move || {
                    let (contributors, node_id) = heard_by.get();
                    view! { <CompactContributorChips contributors fallback_node_id=node_id /> }
                }}
            </dd>

            {move || call.with(|call| call.track_id.clone()).map(|track_id| view! {
                <dt>"Track"</dt>
                <dd><code class="track-link-chip" title=track_id.clone()>{short_id(&track_id, 8)}</code></dd>
            })}

            <dt>"Audio"</dt>
            <dd>
                {move || view! {
                    <div class="compact-detail-actions">
                        <DetectionAudioActions event_id=event_id.clone() has_audio=has_audio.get() />
                    </div>
                    // Embeddings live only as long as the snippet.
                    {has_audio.get().then(|| view! {
                        <SimilarDetections event_id=event_id.clone() results=similar_results />
                    })}
                }}
            </dd>
        </dl>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_names_its_floor_and_never_guesses_one() {
        assert!(list_scope_text(Some(0.4)).contains("ID score below 40%"));
        assert!(list_scope_text(Some(0.4)).contains("reviewed or not"));
        assert!(list_scope_text(None).contains("has not loaded"));
        assert!(!list_scope_text(Some(0.0)).contains("Leaves out"));
    }
}

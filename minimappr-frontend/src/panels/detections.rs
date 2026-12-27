use crate::audio::detection_actions::DetectionAudioActions;
use crate::audio::similar_detections::{SimilarDetections, SimilarDetectionsByEventId};
use crate::event_text::{
    age_class, age_text, duration_text, id_score_text, location_evidence_text, percent_text, report_delay_notice,
};
use crate::layers::cop_highlight::detection_map_anchor;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{row_record_memo, LiveRow};
use crate::panels::row_focus::keep_focus_while_rows_move;
use crate::state::{AppState, ConfigSnapshot, CopItemKind, Detection, MAX_FEED_LEN};
use leptos::prelude::*;

const STALE_AFTER_SECONDS: f64 = 30.0;
const LOST_AFTER_SECONDS: f64 = 300.0;

/// What the list leaves out. The limits are the server's; the ID score limit does
/// not apply to live events, so a fainter call may show until the next poll.
/// What shows without opening the note: that calls are left out, and the limit that hides most.
fn list_scope_summary(config: Option<&ConfigSnapshot>) -> String {
    let lowest_score = config
        .map(|config| config.detection_min_confidence)
        .filter(|score| *score > 0.0)
        .map(|score| format!(", ID score {} or more", percent_text(score)))
        .unwrap_or_default();
    format!("Only the newest calls{lowest_score}")
}

fn list_scope_text(config: Option<&ConfigSnapshot>) -> String {
    let max_age = config
        .and_then(|config| config.cop.as_ref())
        .map(|limits| format!(", none older than {}", duration_text(limits.detections_max_age_seconds)))
        .unwrap_or_default();
    let left_out = match config.map(|config| config.detection_min_confidence) {
        None => "Its age and ID score limits have not loaded.".to_string(),
        Some(score) if score <= 0.0 => "No lowest ID score is set.".to_string(),
        Some(score) => format!(
            "Leaves out calls with an ID score below {}; a new one may show briefly.",
            percent_text(score)
        ),
    };
    format!("Newest {MAX_FEED_LEN} calls at most{max_age}, reviewed or not. {left_out}")
}

#[component]
pub fn DetectionsPane() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let detections = state.detections;
    let config = state.config;
    let similar_results = SimilarDetectionsByEventId::new();
    let now_ms = ticking_now_ms();
    Effect::new(move |_| {
        detections.with(|calls| similar_results.retain_event_ids(calls.iter().map(|call| call.event_id.as_str())));
    });

    view! {
        <div class="tab-pane">
            // One line, so that it takes no room from the calls.
            <details class="list-scope-note">
                <summary>{move || config.with(|config| list_scope_summary(config.as_ref()))}</summary>
                <p role="note" aria-label="What this list shows">
                    {move || config.with(|config| list_scope_text(config.as_ref()))}
                </p>
            </details>
            <Show
                when=move || detections.with(|calls| !calls.is_empty())
                fallback=|| view! { <div class="empty-state">"No recent detections"</div> }
            >
                <ul class="compact-list call-list">
                    <For
                        each=move || {
                            keep_focus_while_rows_move();
                            detections.get()
                        }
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
            body=move || detection_actions(call, similar_results)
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

fn detection_actions(call: Memo<Detection>, similar_results: SimilarDetectionsByEventId) -> impl IntoView {
    // A memo, so that a change elsewhere in the record leaves the buttons and their focus alone.
    let has_audio = Memo::new(move |_| call.with(|call| call.has_audio.unwrap_or(false) || call.snippet_path.is_some()));
    let event_id = call.with_untracked(|call| call.event_id.clone());
    move || view! {
        <div class="compact-detail live-row-actions">
            <DetectionAudioActions event_id=event_id.clone() has_audio=has_audio.get() has_full_page_link=false />
            // Embeddings live only as long as the snippet.
            {has_audio.get().then(|| view! {
                <SimilarDetections event_id=event_id.clone() results=similar_results />
            })}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_names_its_limits_and_never_guesses_one() {
        let recorded: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/ux/fixtures/config.json")).unwrap();
        let text = |min_id_score: f64| {
            let mut config = recorded.clone();
            config["detection_min_confidence"] = min_id_score.into();
            list_scope_text(Some(&serde_json::from_value(config).unwrap()))
        };
        assert_eq!(
            text(0.4),
            "Newest 50 calls at most, none older than 10 min, reviewed or not. \
             Leaves out calls with an ID score below 40%; a new one may show briefly."
        );
        assert!(!text(0.0).contains("Leaves out"));
        assert!(list_scope_text(None).contains("have not loaded"));
    }
}

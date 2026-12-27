//! Rows of single calls, for the label history and the list behind a count.

use crate::analysis_filters::CountBasis;
use crate::audio::detection_actions::DetectionAudioActions;
use crate::event_text::{age_text, id_score_text};
use crate::pages::analysis::filter_address::AnalysisFilters;
use crate::shown_time::ShownTime;
use crate::state::{Detection, ReviewState};
use leptos::prelude::*;

/// The label the call counts under on this basis, and what a person decided about it.
fn counted_label_and_note(call: &Detection, basis: CountBasis) -> (String, Option<String>) {
    let model_label = call.label.clone().unwrap_or_else(|| "No label".to_string());
    match (call.corrected_label(), basis) {
        (Some(correction), CountBasis::Model) => (model_label, Some(format!("corrected to {correction}"))),
        (Some(correction), _) => (correction.to_string(), Some(format!("corrected from {model_label}"))),
        (None, _) => {
            let note = match call.review_state {
                ReviewState::Confirmed => Some("confirmed".to_string()),
                ReviewState::Rejected => Some("rejected".to_string()),
                ReviewState::Unreviewed | ReviewState::Unknown => None,
            };
            (model_label, note)
        }
    }
}

#[component]
pub fn CallTable(filters: AnalysisFilters, #[prop(into)] calls: Signal<Vec<Detection>>) -> impl IntoView {
    view! {
        <table class="data-table label-recent-table">
            <thead>
                <tr>
                    <th>"Heard"</th>
                    <th>"Label"</th>
                    <th>"Node"</th>
                    <th>"ID score"</th>
                    <th>"Audio"</th>
                </tr>
            </thead>
            <tbody>
                <For each=move || calls.get() key=|call| call.event_id.clone() let:call>
                    <CallRow filters call />
                </For>
            </tbody>
        </table>
    }
}

#[component]
fn CallRow(filters: AnalysisFilters, call: Detection) -> impl IntoView {
    // Other filters bring another answer, and with it new rows.
    let values = untrack(|| filters.values());
    let heard_ns = call.sound_time_ns;
    let age = age_text(call.sound_time_ns, js_sys::Date::now());
    let (label, note) = counted_label_and_note(&call, values.basis);
    let has_audio = call.has_audio.unwrap_or(false) || call.snippet_path.is_some();
    view! {
        <tr>
            <td class="mono"><ShownTime time_ns=heard_ns time_zone=values.time_zone /><span class="call-row-note">{age}</span></td>
            <td>{label.clone()}{note.map(|note| view! { <span class="call-row-note">{note}</span> })}</td>
            <td>{call.node_id.clone().unwrap_or_else(|| "—".into())}</td>
            <td><span class="conf-pill">{id_score_text(call.label_confidence)}</span></td>
            <td>
                <div class="call-actions">
                    <DetectionAudioActions event_id=call.event_id has_audio name_elsewhere=Some(label) />
                </div>
            </td>
        </tr>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_names_the_label_it_counts_under() {
        let call = |state: &str, review_label: Option<&str>| -> Detection {
            serde_json::from_value(serde_json::json!({
                "id": "a", "label": "American Robin", "review_state": state, "review_label": review_label,
            }))
            .unwrap()
        };
        let text = |call: &Detection, basis| {
            let (label, note) = counted_label_and_note(call, basis);
            format!("{label}, {}", note.unwrap_or_default())
        };
        let corrected = call("confirmed", Some("Song Sparrow"));
        assert_eq!(text(&corrected, CountBasis::Corrected), "Song Sparrow, corrected from American Robin");
        assert_eq!(text(&corrected, CountBasis::Model), "American Robin, corrected to Song Sparrow");
        assert_eq!(text(&call("confirmed", None), CountBasis::Confirmed), "American Robin, confirmed");
        assert_eq!(text(&call("rejected", None), CountBasis::Model), "American Robin, rejected");
        // A proposal nobody confirmed counts for nothing.
        assert_eq!(text(&call("unreviewed", Some("Veery")), CountBasis::Corrected), "American Robin, ");
    }
}

//! A selected detection.

use super::page_links::{ReviewLink, TrendsLink};
use super::parts::{or_not_recorded, ActionRow, NameAndFacts, TechnicalDetails};
use super::place::{place_of_call, PlaceBlock};
use crate::audio::detection_actions::DetectionAudioActions;
use crate::event_text::{age_text, id_score_text, location_confidence_text, report_delay_notice};
use crate::layers::cop_highlight::detection_map_anchor;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::CenterOnMapButton;
use crate::state::{AppState, Detection, LocationEvidence, ReviewState};
use crate::voice_labels::is_voice;
use leptos::prelude::*;

fn review_badge_class(review_state: ReviewState) -> &'static str {
    match review_state {
        ReviewState::Confirmed => "tone-badge ok",
        ReviewState::Rejected => "tone-badge danger",
        ReviewState::Unreviewed | ReviewState::Unknown => "tone-badge neutral",
    }
}

pub fn covariance_text(covariance_m2: Option<&Vec<Vec<f64>>>) -> String {
    let rows = covariance_m2.map(|matrix| {
        let row_text = |row: &Vec<f64>| row.iter().map(|value| format!("{value:.2}")).collect::<Vec<_>>().join(", ");
        matrix.iter().map(row_text).collect::<Vec<_>>().join("; ")
    });
    or_not_recorded(rows.filter(|rows| !rows.is_empty()).map(|rows| format!("[{rows}] m²")))
}

fn technical_rows(call: &Detection) -> Vec<(&'static str, String)> {
    let is_located = call.location_evidence() == LocationEvidence::Located;
    let mut heard_by: Vec<&str> = call.contributors.iter().map(|contributor| contributor.node_id.as_str()).collect();
    if heard_by.is_empty() {
        heard_by.extend(call.node_id.as_deref());
    }
    let mut rows = vec![
        ("Detection ID", call.event_id.clone()),
        ("Track ID", or_not_recorded(call.track_id.clone())),
        ("Heard by", or_not_recorded(Some(heard_by.join(", ")))),
        ("Category", or_not_recorded(call.label_category.clone())),
        ("Method", or_not_recorded(call.localization_method.clone())),
        ("Capability", or_not_recorded(call.capability_tier.clone())),
        ("Range mode", or_not_recorded(call.localization_range_projection_mode.clone())),
        ("Place score", location_confidence_text(call.confidence)),
    ];
    if is_located {
        // Without a measured distance it describes an assumed point.
        rows.push(("Covariance", covariance_text(call.position_covariance_m2.as_ref())));
    }
    rows
}

/// By the model's label or by the one a person gave, as the review queue sees it.
fn is_voice_call(call: &Detection) -> bool {
    is_voice(call.label.as_deref(), call.label_category.as_deref())
        || is_voice(call.review_label.as_deref(), call.review_label_category.as_deref())
}

#[component]
pub fn SelectedCall(call: Memo<Detection>, #[prop(into)] is_in_feed: Signal<bool>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (nodes, review_drafts) = (state.nodes, state.review_drafts);
    let now_ms = ticking_now_ms();
    let event_id = call.with_untracked(|call| call.event_id.clone());

    let review_call_id = event_id.clone();
    let label = Signal::derive(move || {
        call.with(|call| call.corrected_label().map(str::to_string).or_else(|| call.label.clone()))
    });
    let name = move || label.get().unwrap_or_else(|| "No label".to_string());
    let review_state = {
        let event_id = event_id.clone();
        Memo::new(move |_| {
            let in_record = call.with(|call| call.review_state);
            if is_in_feed.get() {
                return in_record;
            }
            // A review saved after the call left the feed no longer reaches the record.
            review_drafts.with(|drafts| drafts.saved(&event_id).map(|saved| saved.review_state)).unwrap_or(in_record)
        })
    };
    let model_label_notice = move || {
        call.with(|call| {
            call.corrected_label()?;
            Some(format!("The model said {}", call.label.as_deref().unwrap_or("nothing")))
        })
    };
    let has_audio = Memo::new(move |_| call.with(|call| call.has_audio.unwrap_or(false) || call.snippet_path.is_some()));
    let map_anchor = Memo::new(move |_| call.with(|call| nodes.with(|nodes| detection_map_anchor(call, nodes))));

    view! {
        <NameAndFacts name=Signal::derive(name)>
            <span>{move || format!("Heard {}", age_text(call.with(|call| call.sound_time_ns), now_ms.get()))}</span>
            <span class=move || review_badge_class(review_state.get())>{move || review_state.get().as_text()}</span>
            {move || model_label_notice().map(|notice| view! { <span>{notice}</span> })}
            <span>{move || id_score_text(call.with(|call| call.label_confidence))}</span>
        </NameAndFacts>
        {move || call
            .with(|call| report_delay_notice(call.sound_time_ns, call.report_time_ns))
            .map(|notice| view! { <p class="selected-item-warning">{notice}</p> })}
        <PlaceBlock place=Signal::derive(move || call.with(|call| place_of_call(call, now_ms.get()))) />
        <ActionRow>
            <ReviewLink call_id=review_call_id />
            <TrendsLink label is_voice=Signal::derive(move || call.with(is_voice_call)) />
            {move || view! { <DetectionAudioActions event_id=event_id.clone() has_audio=has_audio.get() /> }}
            <CenterOnMapButton map_anchor title="Center the map on where this was, or on what heard it" />
        </ActionRow>
        <TechnicalDetails rows=Signal::derive(move || call.with(technical_rows)) />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_covariance_of_an_assumed_point_is_not_listed() {
        let call = |mode: &str| Detection {
            spatial_display_mode: Some(mode.to_string()),
            position_covariance_m2: Some(vec![vec![9.0, 0.0], vec![0.0, 4.0]]),
            ..Detection::default()
        };
        let covariance = |mode: &str| {
            technical_rows(&call(mode)).into_iter().find(|(label, _)| *label == "Covariance").map(|(_, value)| value)
        };
        assert_eq!(covariance("localized").as_deref(), Some("[9.00, 0.00; 0.00, 4.00] m²"));
        assert_eq!(covariance("bearing_only"), None);
    }
}

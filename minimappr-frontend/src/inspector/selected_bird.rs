//! The selected bird: what is known about where it is, when it was last heard, and
//! the one call that can be played and reviewed for it.

use crate::components::location_cue::LocationCue;
use crate::event_text::{
    age_text, bearing_text, located_coordinates_text, location_evidence_text, percent_text, UNKNOWN_DISTANCE_TEXT,
};
use crate::inspector::linked_call::LinkedCallActions;
use crate::inspector::page_links::TrendsLink;
use crate::inspector::parts::ActionRow;
use crate::inspector::uncertainty_text::distance_text;
use crate::layers::cop_highlight::bird_map_anchor;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::CenterOnMapButton;
use crate::state::{AppState, BirdEntity, LocationEvidence};
use crate::voice_labels::is_voice;
use leptos::prelude::*;

const POSITION_NOT_RECORDED_TEXT: &str = "Position not recorded";

/// Where the bird is, claiming no more than its evidence.
fn bird_location_text(bird: &BirdEntity) -> String {
    let evidence = bird.location_evidence();
    match evidence {
        LocationEvidence::Located => {
            let Some(coordinates) = located_coordinates_text(evidence, bird.position_geo.as_ref()) else {
                return POSITION_NOT_RECORDED_TEXT.to_string();
            };
            match bird.horizontal_uncertainty_m {
                Some(uncertainty_m) => format!("{coordinates} (± {})", distance_text(uncertainty_m)),
                None => format!("{coordinates} (uncertainty not recorded)"),
            }
        }
        LocationEvidence::DirectionOnly => {
            let Some(bearing) = &bird.bearing else {
                return format!("Direction not recorded · {UNKNOWN_DISTANCE_TEXT}");
            };
            let direction = bearing_text(bearing.bearing_deg, bearing.half_width_deg, &bearing.origin_node_id);
            match (bearing.range_min_m, bearing.range_max_m) {
                (Some(nearest_m), Some(farthest_m)) => format!("{direction} · {nearest_m:.0} to {farthest_m:.0} m away"),
                _ => format!("{direction} · {UNKNOWN_DISTANCE_TEXT}"),
            }
        }
        LocationEvidence::HeardOnly => match bird.reporting_node_id.as_deref() {
            Some(node_id) => format!("Heard by {node_id}; place unknown"),
            None => "Place unknown".to_string(),
        },
        LocationEvidence::Unknown => location_evidence_text(evidence).to_string(),
    }
}

/// The age of the shown place, which can be older than the last sound.
fn place_age_label(evidence: LocationEvidence) -> Option<&'static str> {
    match evidence {
        LocationEvidence::Located => Some("Position measured"),
        LocationEvidence::DirectionOnly => Some("Direction measured"),
        LocationEvidence::HeardOnly | LocationEvidence::Unknown => None,
    }
}

/// Follows its record text by text: the action buttons are renewed only for another call,
/// so a poll takes neither the focus nor a playing clip away.
#[component]
pub fn SelectedBird(bird: Memo<BirdEntity>) -> impl IntoView {
    let now_ms = ticking_now_ms();
    let evidence = Memo::new(move |_| bird.with(BirdEntity::location_evidence));
    let nodes = use_context::<AppState>().expect("AppState").nodes;
    let map_anchor = Memo::new(move |_| bird.with(|bird| nodes.with(|nodes| bird_map_anchor(bird, nodes))));
    let linked_call_id = Memo::new(move |_| bird.with(|bird| bird.canonical_detection_id.clone()));

    view! {
        <section class="selected-bird" aria-label="Selected bird">
            <h3 class="stays-in-one-line">{move || bird.with(|bird| bird.species_top_label.clone())}</h3>
            <p class="selected-bird-evidence">
                {move || view! {
                    <LocationCue evidence=evidence.get() />
                    <strong>{location_evidence_text(evidence.get())}</strong>
                }}
            </p>
            <dl class="compact-detail">
                <dt>"Location"</dt>
                <dd>{move || bird.with(bird_location_text)}</dd>
                {move || place_age_label(evidence.get()).map(|label| view! {
                    <dt>{label}</dt>
                    <dd>{move || age_text(bird.with(|bird| bird.last_spatial_update_ns), now_ms.get())}</dd>
                })}
                <dt>"Last heard"</dt>
                <dd>{move || age_text(Some(bird.with(|bird| bird.last_heard_ns)), now_ms.get())}</dd>
                <dt>"Heard"</dt>
                <dd>{move || format!("{}×", bird.with(|bird| bird.detection_count + bird.absorbed_detection_count))}</dd>
                // About the species; a strong match says nothing about the place.
                <dt>"Species match"</dt>
                <dd>{move || percent_text(bird.with(|bird| bird.species_top_probability))}</dd>
                <dt>"Linked call"</dt>
                <dd>{move || view! { <LinkedCallActions call_id=linked_call_id.get() now_ms /> }}</dd>
            </dl>
            <ActionRow>
                <TrendsLink
                    label=Signal::derive(move || Some(bird.with(|bird| bird.species_top_label.clone())))
                    is_voice=Signal::derive(move || bird.with(|bird| is_voice(Some(&bird.species_top_label), None)))
                />
                <CenterOnMapButton map_anchor title="Center the map on where this bird was, or on what heard it" />
            </ActionRow>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::birds_on_map::test_birds::robin;

    #[test]
    fn coordinates_are_shown_only_for_an_estimated_position() {
        // The test bird has a position in every state.
        let mut located = robin("pinpointed");
        assert_eq!(bird_location_text(&located), "40.00000, -88.00000 (uncertainty not recorded)");
        located.horizontal_uncertainty_m = Some(7.6);
        assert_eq!(bird_location_text(&located), "40.00000, -88.00000 (± 8 m)");
        located.horizontal_uncertainty_m = Some(0.3);
        assert_eq!(bird_location_text(&located), "40.00000, -88.00000 (± 0.3 m)");
        located.horizontal_uncertainty_m = Some(0.02);
        assert_eq!(bird_location_text(&located), "40.00000, -88.00000 (± < 0.1 m)");
        assert_eq!(bird_location_text(&robin("direction_known")), "090° ± 10° from creek · Distance unknown");
        assert_eq!(bird_location_text(&robin("heard_nearby")), "Heard by creek; place unknown");
        assert_eq!(bird_location_text(&robin("a_new_state")), "Location not recorded");
    }

    #[test]
    fn a_measured_range_band_is_stated() {
        let mut bird = robin("direction_known");
        let bearing = bird.bearing.as_mut().unwrap();
        (bearing.range_min_m, bearing.range_max_m) = (Some(30.0), Some(80.0));
        assert_eq!(bird_location_text(&bird), "090° ± 10° from creek · 30 to 80 m away");
    }
}

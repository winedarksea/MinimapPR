//! Where a selected call or track was, and what that rests on. Coordinates come out
//! only for a measured position.

use super::uncertainty_text::position_uncertainty_text;
use crate::event_text::{
    age_text, bearing_text, located_coordinates_text, location_confidence_text, location_evidence_text,
    UNKNOWN_DISTANCE_TEXT,
};
use crate::state::{Detection, GeoPoint, LocationEvidence, Track};
use leptos::prelude::*;

const POSITION_TIME_NOT_RECORDED: &str = "Time of the position not recorded";

#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub evidence: LocationEvidence,
    /// What is known and what is not, most important first.
    pub lines: Vec<String>,
}

fn measured_position_text(evidence: LocationEvidence, geo: Option<&GeoPoint>) -> String {
    let Some(coordinates) = located_coordinates_text(evidence, geo) else {
        return "Coordinates not recorded".to_string();
    };
    match geo.and_then(|geo| geo.alt_m) {
        Some(altitude_m) => format!("{coordinates} · altitude {altitude_m:.0} m"),
        None => coordinates,
    }
}

pub fn place_of_call(call: &Detection, now_ms: f64) -> Place {
    let evidence = call.location_evidence();
    let lines = match evidence {
        LocationEvidence::Located => vec![
            measured_position_text(evidence, call.position_geo.as_ref()),
            position_uncertainty_text(call.position_covariance_m2.as_ref()),
            match call.position_measured_ns() {
                Some(measured_ns) => format!("Position measured {}", age_text(Some(measured_ns), now_ms)),
                None if call.position_is_carried_over_from_track => {
                    format!("From its track, not from this call. {POSITION_TIME_NOT_RECORDED}")
                }
                None => POSITION_TIME_NOT_RECORDED.to_string(),
            },
            location_confidence_text(call.confidence),
        ],
        LocationEvidence::DirectionOnly => vec![
            match &call.solve_bearing {
                Some(bearing) => bearing_text(bearing.bearing_deg, bearing.half_width_deg, &bearing.origin_node_id),
                None => "Angle not recorded".to_string(),
            },
            UNKNOWN_DISTANCE_TEXT.to_string(),
        ],
        LocationEvidence::HeardOnly => vec![
            match &call.node_id {
                Some(node_id) => format!("At {node_id}"),
                None => "Node not recorded".to_string(),
            },
            "Direction and distance unknown".to_string(),
        ],
        LocationEvidence::Unknown => vec!["The server did not say how this place was found".to_string()],
    };
    Place { evidence, lines }
}

pub fn place_of_track(track: &Track) -> Place {
    let evidence = track.location_evidence();
    let lines = match evidence {
        LocationEvidence::Located => vec![
            measured_position_text(evidence, track.position_geo.as_ref()),
            position_uncertainty_text(track.position_covariance_m2.as_ref()),
            POSITION_TIME_NOT_RECORDED.to_string(),
        ],
        // A track has no bearing of its own; its calls have.
        LocationEvidence::DirectionOnly | LocationEvidence::HeardOnly => {
            vec!["Direction and distance unknown".to_string()]
        }
        LocationEvidence::Unknown => {
            vec!["Live updates do not say whether the position was measured; the next full update does".to_string()]
        }
    };
    Place { evidence, lines }
}

/// The three signs of the map: an ear, a wedge, a ring around a point.
#[component]
fn EvidenceIcon(evidence: LocationEvidence) -> AnyView {
    match evidence {
        LocationEvidence::Located => view! {
            <svg class="selected-item-place-icon" viewBox="0 0 24 24" aria-hidden="true">
                <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 2.3" />
                <circle cx="12" cy="12" r="3.5" fill="currentColor" />
            </svg>
        }
        .into_any(),
        LocationEvidence::DirectionOnly => view! {
            <svg class="selected-item-place-icon" viewBox="0 0 24 24" aria-hidden="true">
                <path d="M4 20 L12 3 A19 19 0 0 1 21 12 Z" fill="currentColor" fill-opacity="0.35" stroke="currentColor"
                    stroke-width="2" stroke-linejoin="round" />
            </svg>
        }
        .into_any(),
        LocationEvidence::HeardOnly => view! {
            <span class="material-symbols-rounded selected-item-place-icon" aria-hidden="true">"hearing"</span>
        }
        .into_any(),
        LocationEvidence::Unknown => view! {
            <span class="material-symbols-rounded selected-item-place-icon" aria-hidden="true">"help"</span>
        }
        .into_any(),
    }
}

#[component]
pub fn PlaceBlock(#[prop(into)] place: Signal<Place>) -> impl IntoView {
    let evidence = Memo::new(move |_| place.with(|place| place.evidence));
    view! {
        <div class="selected-item-place">
            {move || view! { <EvidenceIcon evidence=evidence.get() /> }}
            <div class="selected-item-place-text">
                <strong>{move || location_evidence_text(evidence.get())}</strong>
                {move || place.get().lines.into_iter().map(|line| view! { <span>{line}</span> }).collect_view()}
            </div>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW_MS: f64 = 1_781_103_600_000.0;
    const HEARD_NS: i64 = 1_781_103_580_000_000_000;

    fn call(mode: &str) -> Detection {
        Detection {
            node_id: Some("orchard".to_string()),
            spatial_display_mode: Some(mode.to_string()),
            position_geo: Some(GeoPoint { lat: 40.5, lon: -87.25, alt_m: Some(226.0) }),
            confidence: Some(0.12),
            sound_time_ns: Some(HEARD_NS),
            ..Detection::default()
        }
    }

    #[test]
    fn only_a_measured_position_gives_coordinates_and_a_time() {
        let located = place_of_call(&call("localized"), NOW_MS).lines;
        assert_eq!(located[0], "40.50000, -87.25000 · altitude 226 m");
        assert_eq!(located[2], "Position measured 20 s ago");
        for mode in ["bearing_only", "node_only", "something new"] {
            let text = place_of_call(&call(mode), NOW_MS).lines.join(" ");
            assert!(!text.contains("40.5") && !text.contains("226") && !text.contains("measured 20"), "{mode}: {text}");
        }
    }

    #[test]
    fn an_assumed_distance_is_no_position() {
        let mut projected = call("localized");
        projected.localization_range_projection_mode = Some("range_bearing_projected".to_string());
        let place = place_of_call(&projected, NOW_MS);
        assert_eq!(place.evidence, LocationEvidence::DirectionOnly);
        assert_eq!(place.lines, ["Angle not recorded", "Distance unknown"]);
    }

    #[test]
    fn a_position_taken_from_the_track_does_not_get_the_time_of_the_call() {
        let mut carried_over = call("localized");
        carried_over.position_is_carried_over_from_track = true;
        let time_line = &place_of_call(&carried_over, NOW_MS).lines[2];
        assert!(time_line.contains("From its track") && time_line.contains("not recorded"), "{time_line}");
    }

    #[test]
    fn a_track_never_claims_a_time_and_a_live_one_no_place() {
        let track = |tier: Option<&str>| -> Track {
            serde_json::from_value(serde_json::json!({
                "id": "t", "capability_tier": tier, "last_seen_ns": HEARD_NS,
                "position_geo": {"lat": 40.5, "lon": -87.25, "alt_m": null},
            }))
            .unwrap()
        };
        let located = place_of_track(&track(Some("2d"))).lines;
        assert_eq!(located, ["40.50000, -87.25000", "Uncertainty not recorded", POSITION_TIME_NOT_RECORDED]);
        let live = place_of_track(&track(None));
        assert_eq!(live.evidence, LocationEvidence::Unknown);
        assert!(!live.lines.join(" ").contains("40.5"));
    }
}

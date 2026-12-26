//! A selected zone and what is in it.

use super::parts::{or_not_recorded, words_of, NameAndFacts, TechnicalDetails};
use crate::state::{AppState, PolledFeed, ZoneOccupancyState, ZoneSpec};
use crate::workspace::section_status::SectionStatus;
use leptos::prelude::*;

/// Without an answer nothing is known: not the same as clear.
fn occupancy_text(status: &SectionStatus, occupancy: Option<&ZoneOccupancyState>) -> &'static str {
    match (status, occupancy) {
        (SectionStatus::Loading | SectionStatus::Failed { .. }, _) => "Occupancy not loaded",
        (_, Some(occupancy)) if occupancy.occupied => "Occupied",
        (SectionStatus::NotUpdating { .. }, _) => "Clear at last update",
        _ => "Clear",
    }
}

/// "interest_zone" and "interest" both read "Interest zone".
fn zone_type_text(zone_type: &str) -> String {
    let words = words_of(zone_type);
    if zone_type.is_empty() || words.to_lowercase().ends_with("zone") {
        words
    } else {
        format!("{words} zone")
    }
}

#[component]
pub fn SelectedZone(zone: Memo<ZoneSpec>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let zone_occupancy = state.zone_occupancy;
    let availability = state.feed_health.availability(PolledFeed::ZoneOccupancy);
    let status = Memo::new(move |_| availability.with(|availability| {
        SectionStatus::new(availability, zone_occupancy.with(Vec::len))
    }));
    let occupancy = Memo::new(move |_| {
        zone.with(|zone| zone_occupancy.with(|all| all.iter().find(|occupancy| occupancy.zone_id == zone.id).cloned()))
    });
    let is_occupied = move || occupancy.with(|occupancy| occupancy.as_ref().is_some_and(|occupancy| occupancy.occupied));
    let in_the_zone = move || {
        occupancy.with(|occupancy| {
            let labels = &occupancy.as_ref()?.occupying_labels;
            (!labels.is_empty()).then(|| format!("In it: {}", labels.join(", ")))
        })
    };
    let technical_rows = move || {
        let tracks = occupancy.with(|occupancy| occupancy.as_ref().map(|occupancy| occupancy.occupying_track_ids.join(", ")));
        zone.with(|zone| {
            vec![
                ("Zone ID", zone.id.clone()),
                ("Vertices", zone.polygon_geo.len().to_string()),
                ("Tracks in it", tracks.filter(|ids| !ids.is_empty()).unwrap_or_else(|| "None reported".to_string())),
                ("Type", or_not_recorded(Some(zone.zone_type.clone()))),
            ]
        })
    };

    view! {
        <NameAndFacts name=Signal::derive(move || zone.with(|zone| zone.name.clone()))>
            <span class=move || if is_occupied() { "tone-badge warn" } else { "tone-badge neutral" }>
                {move || status.with(|status| occupancy.with(|occupancy| occupancy_text(status, occupancy.as_ref())))}
            </span>
            <span>{move || zone.with(|zone| zone_type_text(&zone.zone_type))}</span>
        </NameAndFacts>
        {move || in_the_zone().map(|text| view! { <p class="selected-item-message">{text}</p> })}
        <TechnicalDetails rows=Signal::derive(technical_rows) />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_type_names_the_zone_once() {
        assert_eq!(zone_type_text("interest_zone"), "Interest zone");
        assert_eq!(zone_type_text("exclusion"), "Exclusion zone");
        assert_eq!(zone_type_text("zone"), "Zone");
        assert_eq!(zone_type_text(""), "Not recorded");
    }
}

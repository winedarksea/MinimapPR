//! The part of the map legend that explains what is known about where a sound was.

use crate::components::location_cue::LocationCue;
use crate::event_text::location_evidence_text;
use crate::state::LocationEvidence;
use leptos::prelude::*;

const EXPLAINED_EVIDENCE: [(LocationEvidence, &str); 3] = [
    (LocationEvidence::Located, "ring; the area around it is the uncertainty"),
    (LocationEvidence::DirectionOnly, "wedge from the node; open end: distance unknown"),
    (LocationEvidence::HeardOnly, "in Heard nearby or beside the node; place unknown"),
];

#[component]
pub fn LocationLegend() -> impl IntoView {
    view! {
        <div class="legend-group location-legend">
            <div class="legend-group-label">"Birds and calls"</div>
            {EXPLAINED_EVIDENCE.map(|(evidence, explanation)| view! {
                <span class="legend-item">
                    <LocationCue evidence />
                    <span>
                        <strong>{location_evidence_text(evidence)}</strong>
                        {format!(": {explanation}")}
                    </span>
                </span>
            })}
        </div>
    }
}

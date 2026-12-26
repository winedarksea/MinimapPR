//! The symbol for what is known about a place: a ring is an estimated position, a
//! wedge a direction, an ear a sound that was only heard. The map's own labels and
//! chips (`maplibre-interop.js`) use the same classes. Always pair it with
//! `location_evidence_text`; the symbol itself is hidden from screen readers.

use crate::state::LocationEvidence;
use leptos::prelude::*;

#[component]
pub fn LocationCue(evidence: LocationEvidence) -> impl IntoView {
    let class = match evidence {
        LocationEvidence::Located => "location-cue location-cue-position",
        LocationEvidence::DirectionOnly => "location-cue location-cue-direction",
        LocationEvidence::HeardOnly => "location-cue location-cue-heard",
        LocationEvidence::Unknown => "location-cue location-cue-unknown",
    };
    view! { <span class=class aria-hidden="true"></span> }
}

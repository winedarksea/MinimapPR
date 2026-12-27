//! The way from a call's page to its place on the live map.

use super::detection_record::DetectionRecordLoad;
use crate::components::encoded_link::EncodedLink;
use crate::layers::cop_highlight::detection_map_anchor;
use crate::pages::cop::call_on_live_map_address;
use crate::state::{AppState, Detection, LocationEvidence};
use leptos::prelude::*;

/// What the link promises; `None` for a call that has no place or direction of its own.
fn what_the_map_shows(call: &Detection) -> Option<&'static str> {
    match call.location_evidence() {
        LocationEvidence::Located => Some("Show on the live map where this was heard"),
        LocationEvidence::DirectionOnly => Some("Show on the live map the direction this came from"),
        LocationEvidence::HeardOnly | LocationEvidence::Unknown => None,
    }
}

#[component]
pub(super) fn ShowOnMapLink(record_load: RwSignal<DetectionRecordLoad>) -> impl IntoView {
    let nodes = use_context::<AppState>().expect("AppState").nodes;
    let shown = Memo::new(move |_| {
        let call = record_load.with(|load| load.live_map_record().cloned())?;
        nodes.with(|nodes| detection_map_anchor(&call, nodes))?;
        what_the_map_shows(&call).map(|title| (call.event_id, title))
    });
    move || {
        shown.get().map(|(call_id, title)| view! {
            <EncodedLink class="btn-sm" title href=call_on_live_map_address(&call_id)>"Show on map"</EncodedLink>
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_call_with_a_place_or_a_direction_leads_to_the_map() {
        let is_offered = |mode: &str| {
            what_the_map_shows(&Detection { spatial_display_mode: Some(mode.to_string()), ..Detection::default() }).is_some()
        };
        assert_eq!(["localized", "bearing_only", "node_only", "something_new"].map(is_offered), [true, true, false, false]);
    }
}

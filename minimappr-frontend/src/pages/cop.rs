use crate::layers::cop_highlight::detection_map_anchor;
use crate::map::bindings::pan_to;
use crate::state::AppState;
use crate::workspace::live_map_panels::{use_shown_live_map_panel, LiveMapPanel};
use crate::workspace::MapWorkspace;
use leptos::prelude::*;

#[component]
pub fn CopPage() -> impl IntoView {
    let workspace = view! { <MapWorkspace /> };
    // After the workspace: its own first centering must run before this one.
    center_on_call_from_another_page();
    workspace
}

fn center_on_call_from_another_page() {
    let state = use_context::<AppState>().expect("AppState");
    let shown_panel = use_shown_live_map_panel();
    Effect::new(move |_| {
        let Some(call) = state.call_to_show_on_map.get() else { return };
        // A place in a node's position may still be on its way with the first list.
        let has_a_list = state.nodes.with(|nodes| !nodes.is_empty())
            || state.tracks.with(|tracks| !tracks.is_empty())
            || state.detections.with(|calls| !calls.is_empty());
        shown_panel.show(LiveMapPanel::Map);
        let place = state.nodes.with(|nodes| detection_map_anchor(&call, nodes));
        if let Some((lat, lon)) = place {
            pan_to(lat, lon); // From then on the map does not center itself either.
        }
        // Only once: each empty list would take the map back from whoever has moved it.
        if place.is_some() || has_a_list {
            // The selection keeps the record from here on, once it has read it.
            state.selected_item.with_untracked(|_| ());
            state.call_to_show_on_map.set(None);
        }
    });
}

//! The way to the menu of a map point without a right mouse button: press this, then tap the
//! place. Only phones show it (`phone-live-map.css`).

use super::bindings::set_map_point_picking;
use crate::state::AppState;
use leptos::prelude::*;

#[component]
pub fn MapPointButton() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (menu, zone_draft) = (state.map_context_menu, state.zone_draft);
    let is_picking = RwSignal::new(false);
    // Ends with the point, or when an outline takes the taps on the map.
    Effect::new(move |_| {
        if menu.with(Option::is_some) || zone_draft.with(Option::is_some) {
            is_picking.set(false);
        }
    });
    Effect::new(move |_| set_map_point_picking(is_picking.get()));
    on_cleanup(|| set_map_point_picking(false));

    view! {
        <button
            type="button"
            class="map-toolbar-toggle map-point-button"
            aria-pressed=move || is_picking.get().to_string()
            on:click=move |_| {
                menu.set(None);
                is_picking.update(|is_picking| *is_picking = !*is_picking);
            }
        >
            <span class="material-symbols-rounded" aria-hidden="true">"add_location"</span>
            <span>{move || if is_picking.get() { "Tap a place on the map" } else { "Map point" }}</span>
        </button>
    }
}

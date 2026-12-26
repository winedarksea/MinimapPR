//! The zones section of the right dock: every zone, and the way to add one.

use super::zones::draft::ZoneDraft;
use super::zones::row::{begin_zone_draft_on_map, ZoneRow};
use super::zones::save::ADD_ZONE_BUTTON_ID;
use crate::state::AppState;
use leptos::prelude::*;

/// Unique without asking the server; a readable one can be typed in the editor.
pub fn next_zone_id() -> String {
    format!("zone-{}", js_sys::Date::now() as i64)
}

#[component]
pub fn ZonesPane() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (zones, zone_draft) = (state.zones, state.zone_draft);
    let is_drawing = Memo::new(move |_| zone_draft.with(Option::is_some));
    let ids = Memo::new(move |_| zones.with(|zones| zones.iter().map(|zone| zone.id.clone()).collect::<Vec<_>>()));
    let add_zone = move |_| begin_zone_draft_on_map(&state, ZoneDraft::new_zone(next_zone_id()));

    view! {
        <div class="tab-pane">
            <div class="zones-pane-actions">
                <button
                    type="button"
                    id=ADD_ZONE_BUTTON_ID
                    class="btn-sm"
                    disabled=move || is_drawing.get()
                    title=move || is_drawing.get().then_some("Save or cancel the open outline first")
                    on:click=add_zone
                >
                    <span class="material-symbols-rounded" aria-hidden="true">"add"</span>
                    " Add zone"
                </button>
            </div>
            {move || ids.with(Vec::is_empty).then(|| view! { <div class="empty-state">"No zones configured"</div> })}
            <ul class="compact-list">
                <For
                    each=move || ids.get()
                    key=|id| id.clone()
                    children=move |id| {
                        let first_copy = zones.with_untracked(|zones| zones.iter().find(|zone| zone.id == id).cloned());
                        first_copy.map(|first_copy| view! { <ZoneRow first_copy /> })
                    }
                />
            </ul>
        </div>
    }
}

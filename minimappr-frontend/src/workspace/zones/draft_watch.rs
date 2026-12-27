//! What concerns the zone draft on every page, also where it is not shown.

use super::draft::ZoneDraft;
use crate::state::{AppState, ZoneSpec};
use leptos::ev;
use leptos::prelude::*;

/// Once for the whole app.
pub fn watch_zone_draft(state: &AppState) {
    let (zone_draft, zones) = (state.zone_draft, state.zones);
    let listener = window_event_listener(ev::beforeunload, move |event| {
        if zone_draft.with_untracked(|draft| draft.as_ref().is_some_and(ZoneDraft::has_changes)) {
            event.prevent_default();
        }
    });
    on_cleanup(move || listener.remove());
    Effect::new(move |_| zones.with(|zones| note_stored_zones(zone_draft, zones)));
}

/// So that a zone which was stored without an answer, and is gone later, counts as deleted.
pub fn note_stored_zones(zone_draft: RwSignal<Option<ZoneDraft>>, stored: &[ZoneSpec]) {
    let seen = zone_draft.with_untracked(|draft| draft.as_ref().and_then(|draft| draft.newly_seen_among(stored)).cloned());
    if let Some(seen) = seen {
        zone_draft.update(|draft| {
            if let Some(draft) = draft {
                draft.note_seen_stored(seen);
            }
        });
    }
}

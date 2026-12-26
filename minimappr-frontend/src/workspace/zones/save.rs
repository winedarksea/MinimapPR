//! From the drawn outline to the stored zone.

use super::draft::{SaveStep, ZoneDraft};
use super::usage::{check_usage, PlannedChange};
use crate::api::{refresh_zones, save_zone_change, ChangeProblem, ZoneChange};
use crate::state::{AppState, CopItemKind, ZoneSpec};
use crate::ui::cop_sidebar_element_id;
use crate::workspace::zones_pane::next_zone_id;
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;

pub const ADD_ZONE_BUTTON_ID: &str = "add-zone";

/// The control that had the focus is gone; without this the keyboard starts at the top again.
/// `zone_id`: its row in the zones pane, else the button for a new zone.
pub fn focus_zones_pane(zone_id: Option<String>) {
    request_animation_frame(move || {
        let document = web_sys::window().and_then(|window| window.document());
        let element = document.and_then(|document| {
            zone_id
                .and_then(|id| document.get_element_by_id(&cop_sidebar_element_id(CopItemKind::Zone, &id)))
                .and_then(|row| row.query_selector("summary").ok().flatten())
                .or_else(|| document.get_element_by_id(ADD_ZONE_BUTTON_ID))
        });
        if let Some(element) = element.and_then(|element| element.dyn_into::<web_sys::HtmlElement>().ok()) {
            let _ = element.focus();
        }
    });
}

/// Shows a saved zone at once; the refresh corrects a poll that was asked before the save.
pub fn show_saved_zone(state: &AppState, saved: ZoneSpec) {
    state.zones.update(|zones| match zones.iter_mut().find(|zone| zone.id == saved.id) {
        Some(zone) => *zone = saved,
        None => zones.push(saved),
    });
    let state = state.clone();
    spawn_local(async move { refresh_zones(&state).await });
}

fn update_draft(state: &AppState, update: impl FnOnce(&mut ZoneDraft)) {
    state.zone_draft.update(|draft| {
        if let Some(draft) = draft {
            update(draft);
        }
    });
}

/// The explicit way to a second zone while the first attempt may be stored.
pub fn save_draft_as_another_zone(state: &AppState) {
    update_draft(state, |draft| draft.become_another_zone(next_zone_id()));
    save_zone_draft(state);
}

/// Also the answer to the question of `SaveStep::NeedsConfirmation`.
pub fn save_zone_draft(state: &AppState) {
    let Some(draft) = state.zone_draft.get_untracked().filter(|draft| !draft.is_saving()) else { return };
    let change = match draft.change_to_save() {
        Ok(Some(change)) => change,
        Ok(None) => return state.zone_draft.set(None),
        Err(problem) => return update_draft(state, |draft| draft.save_failed(format!("Not saved. {problem}"))),
    };
    update_draft(state, |draft| draft.begin_save());
    let state = state.clone();
    spawn_local(async move {
        if let ZoneChange::Reshape { zone_id, .. } = &change {
            // Asked again when the uses are no longer those that were confirmed.
            let sentences = check_usage(zone_id, PlannedChange::NewOutline).await;
            if !sentences.is_empty() && *draft.step() != SaveStep::NeedsConfirmation(sentences.clone()) {
                return update_draft(&state, |draft| draft.ask_for_confirmation(sentences));
            }
        }
        match save_zone_change(&change).await {
            Ok(saved) => {
                let zone_id = saved.id.clone();
                show_saved_zone(&state, saved);
                state.zone_draft.set(None);
                state.select_cop_item(CopItemKind::Zone, zone_id.clone());
                focus_zones_pane(Some(zone_id));
            }
            Err(ChangeProblem::NotSaved(reason)) => update_draft(&state, |draft| draft.save_failed(reason)),
            Err(ChangeProblem::NotAnswered(reason)) => {
                update_draft(&state, |draft| draft.save_unanswered(change, reason));
            }
            Err(ChangeProblem::MayBeStored(reason)) => update_draft(&state, |draft| draft.zone_may_be_stored(reason)),
            Err(ChangeProblem::ChangedElsewhere { reason, stored }) => {
                update_draft(&state, |draft| draft.outline_changed_elsewhere(&stored, reason));
            }
        }
    });
}

//! From the drawn outline to the stored zone.

use super::draft::{SaveStep, ZoneDraft};
use super::draft_watch::note_stored_zones;
use super::usage::{check_usage, PlannedChange};
use crate::api::{refresh_zones, send_changed_zone, stored_zones_for, ChangeProblem, ZoneChange};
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

/// What the open problem offers: a second zone, or the deleted one again.
pub fn take_save_offer(state: &AppState) {
    let Some(before) = state.zone_draft.get_untracked() else { return };
    let Some(taken) = before.with_offer_taken(next_zone_id()) else { return };
    match taken.change_to_save() {
        Ok(Some(change)) => {
            state.zone_draft.set(Some(taken.clone()));
            send_change(state, change, taken, Some(before));
        }
        Ok(None) => {}
        Err(problem) => update_draft(state, |draft| draft.offer_failed(format!("{}. {problem}", taken.not_saved()))),
    }
}

/// Also the answer to the question of `SaveStep::NeedsConfirmation`.
pub fn save_zone_draft(state: &AppState) {
    let Some(draft) = state.zone_draft.get_untracked().filter(|draft| !draft.is_saving()) else { return };
    match draft.change_to_save() {
        Ok(Some(change)) => send_change(state, change, draft, None),
        Ok(None) => state.zone_draft.set(None),
        Err(problem) => update_draft(state, |draft| draft.save_failed(format!("{}. {problem}", draft.not_saved()))),
    }
}

/// Answers with the zone as saved. The draft remembers what was sent until it is refused.
async fn store_change(state: &AppState, change: &ZoneChange) -> Result<ZoneSpec, ChangeProblem> {
    let stored = stored_zones_for(change).await?;
    note_stored_zones(state.zone_draft, &stored);
    let zone = change.applied_to(&stored)?;
    update_draft(state, |draft| draft.note_sent(zone.clone()));
    let answer = send_changed_zone(change, &zone).await;
    if let Err(ChangeProblem::NotSaved(_)) = &answer {
        update_draft(state, ZoneDraft::forget_last_sent);
    }
    answer.map(|()| zone)
}

/// `before_offer`: the draft to return to when nothing was stored.
fn send_change(state: &AppState, change: ZoneChange, draft: ZoneDraft, before_offer: Option<ZoneDraft>) {
    update_draft(state, ZoneDraft::begin_save);
    let state = state.clone();
    spawn_local(async move {
        if let ZoneChange::Reshape { zone_id, .. } = &change {
            // Asked again when the uses are no longer those that were confirmed.
            let sentences = check_usage(zone_id, PlannedChange::NewOutline).await;
            if !sentences.is_empty() && *draft.step() != SaveStep::NeedsConfirmation(sentences.clone()) {
                return update_draft(&state, |draft| draft.ask_for_confirmation(sentences));
            }
        }
        match store_change(&state, &change).await {
            Ok(saved) => {
                let zone_id = saved.id.clone();
                show_saved_zone(&state, saved);
                state.zone_draft.set(None);
                state.select_cop_item(CopItemKind::Zone, zone_id.clone());
                focus_zones_pane(Some(zone_id));
            }
            Err(ChangeProblem::NotSaved(reason)) => update_draft(&state, |draft| match before_offer {
                Some(before_offer) => {
                    *draft = before_offer;
                    draft.offer_failed(reason);
                }
                None => draft.save_failed(reason),
            }),
            Err(ChangeProblem::NotAnswered(reason)) => update_draft(&state, |draft| draft.save_failed(reason)),
            Err(ChangeProblem::AskFirst { reason, offer }) => update_draft(&state, |draft| draft.ask_first(offer, reason)),
            Err(ChangeProblem::ChangedElsewhere { reason, stored }) => {
                update_draft(&state, |draft| draft.outline_changed_elsewhere(&stored, reason));
            }
        }
    });
}

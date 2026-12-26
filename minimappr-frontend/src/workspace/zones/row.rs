//! One zone in the zones pane. Open, it offers what can be done with the zone.

use super::draft::ZoneDraft;
use super::outline::{open_outline, outline_center, MIN_OUTLINE_POINTS};
use super::removal::{RemovalQuestion, ZoneRemoval};
use super::rename::{RenameForm, ZoneRename};
use super::save::focus_zones_pane;
use crate::panels::live_row::{row_record_memo, LiveRow};
use crate::state::{AppState, CopItemKind, ZoneSpec};
use leptos::prelude::*;

/// Opens the editor. The zones become visible, or a saved one would seem lost.
/// An open draft stays: it may hold unsaved points, or be waiting for the server.
pub fn begin_zone_draft_on_map(state: &AppState, draft: ZoneDraft) {
    if state.zone_draft.with_untracked(Option::is_some) {
        return;
    }
    if !state.map_layers.with_untracked(|layers| layers.zones) {
        state.map_layers.update(|layers| layers.zones = true);
    }
    state.zone_draft.set(Some(draft));
}

#[component]
pub fn ZoneRow(first_copy: ZoneSpec) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (zones, occupancy) = (state.zones, state.zone_occupancy);
    let id = first_copy.id.clone();
    let zone = {
        let id = id.clone();
        row_record_memo(first_copy, move || zones.with(|zones| zones.iter().find(|zone| zone.id == id).cloned()))
    };
    let occupied = {
        let id = id.clone();
        Memo::new(move |_| occupancy.with(|all| all.iter().find(|entry| entry.zone_id == id).map(|entry| entry.occupied)))
    };
    let center = Signal::derive(move || {
        zone.with(|zone| outline_center(&open_outline(&zone.polygon_geo))).map(|[lat, lon]| (lat, lon))
    });
    let (rename, removal) = (ZoneRename::new(), ZoneRemoval::new());

    let summary = move || view! {
        <span class="row-label zone-row-name">{move || zone.with(|zone| zone.name.clone())}</span>
        <span class="row-summary-meta">
            <span class="conf-pill">{move || zone.with(|zone| zone.zone_type.replace('_', " "))}</span>
            <span class="conf-pill" class:zone-occupied=move || occupied.get() == Some(true)>
                {move || match occupied.get() {
                    Some(true) => "occupied",
                    Some(false) => "clear",
                    None => "occupancy unknown",
                }}
            </span>
            <span class="row-chevron" aria-hidden="true">"▾"</span>
        </span>
    };
    let body = move || view! { <ZoneRowBody zone rename removal /> };
    view! {
        <LiveRow
            kind=CopItemKind::Zone
            id
            is_dimmed=Signal::stored(false)
            map_anchor=center
            summary=ViewFn::from(summary)
            body=ViewFn::from(body)
        />
    }
}

#[component]
fn ZoneRowBody(zone: Memo<ZoneSpec>, rename: ZoneRename, removal: ZoneRemoval) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let zone_draft = state.zone_draft;
    let has_outline = Memo::new(move |_| zone.with(|zone| open_outline(&zone.polygon_geo).len() >= MIN_OUTLINE_POINTS));
    let is_drawing = Memo::new(move |_| zone_draft.with(Option::is_some));
    let is_renaming = Memo::new(move |_| rename.is_open());
    let is_asking = Memo::new(move |_| removal.is_open());
    let focus_row = Callback::new(move |()| {
        // `None` when the row went away during a request.
        if let Some(zone) = zone.try_get_untracked() {
            focus_zones_pane(Some(zone.id));
        }
    });
    let edit_outline = {
        let state = state.clone();
        move |_| begin_zone_draft_on_map(&state, zone.with_untracked(ZoneDraft::reshape))
    };

    view! {
        <div class="zone-row-body">
            {move || (!has_outline.get()).then(|| view! {
                <p class="zone-row-hint">"This zone has no outline yet, so it is not on the map and no sound is ever in it. Edit its outline to draw one."</p>
            })}
            {move || if is_renaming.get() {
                view! { <RenameForm zone rename on_closed=focus_row /> }.into_any()
            } else if is_asking.get() {
                view! { <RemovalQuestion zone removal on_closed=focus_row /> }.into_any()
            } else {
                let edit_outline = edit_outline.clone();
                view! {
                    <div class="row-actions">
                        <button type="button" class="btn-sm" on:click=move |_| rename.begin(zone.with_untracked(|zone| zone.name.clone()))>
                            "Rename"
                        </button>
                        <button
                            type="button"
                            class="btn-sm"
                            disabled=move || is_drawing.get()
                            title=move || is_drawing.get().then_some("Save or cancel the open outline first")
                            on:click=edit_outline
                        >
                            "Edit outline"
                        </button>
                        <button
                            type="button"
                            class="btn-sm btn-sm--danger"
                            disabled=move || is_drawing.get()
                            title=move || is_drawing.get().then_some("Save or cancel the open outline first")
                            on:click=move |_| removal.ask(zone.with_untracked(|zone| zone.id.clone()))
                        >
                            "Delete"
                        </button>
                    </div>
                }.into_any()
            }}
            {move || removal.refusal().map(|reason| view! { <p class="row-error" role="alert">{reason}</p> })}
        </div>
    }
}

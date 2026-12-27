//! The panel over the map while a zone is drawn or reshaped.

use super::draft::{NewZoneDetails, OutlineEvent, SaveStep, ZoneDraft, ZoneDraftPurpose, ZONE_TYPES};
use super::outline::outline_problem;
use super::save::{focus_zones_pane, save_zone_draft, take_save_offer};
use super::starter_square::StarterSquareRow;
use super::usage::{UsageList, UsageSentence};
use crate::map::bindings::{begin_zone_draft, end_zone_draft, fit_map_to_zone_draft, show_zone_draft};
use crate::api::SaveOffer;
use crate::state::AppState;
use leptos::ev;
use leptos::prelude::*;
use serde_json::json;
use wasm_bindgen::prelude::Closure;
use wasm_bindgen::JsCast;

/// The part of the page where Escape means "cancel the outline". The audio drawer,
/// which can be open above it, has its own.
const WORKSPACE_SELECTOR: &str = ".cop-workspace";
const NEW_ZONE_FORM_ID: &str = "new-zone-form";

#[component]
pub fn ZoneEditor() -> impl IntoView {
    let draft = use_context::<AppState>().expect("AppState").zone_draft;
    let is_open = Memo::new(move |_| draft.with(Option::is_some));
    move || is_open.get().then(|| view! { <OpenZoneEditor /> })
}

/// `None` once the draft is closed.
fn draft_memo<T: Clone + PartialEq + Send + Sync + 'static>(
    draft: RwSignal<Option<ZoneDraft>>,
    read: impl Fn(&ZoneDraft) -> T + Send + Sync + 'static,
) -> Memo<Option<T>> {
    Memo::new(move |_| draft.with(|draft| draft.as_ref().map(&read)))
}

/// Draws the points and reports what is done to them, as long as the panel is open.
fn connect_map(draft: RwSignal<Option<ZoneDraft>>) {
    let on_event = Closure::<dyn FnMut(String, u32, f64, f64)>::new(move |kind: String, index: u32, lat: f64, lon: f64| {
        let Some(event) = OutlineEvent::from_js(&kind, index as usize, [lat, lon]) else {
            return log::error!("unknown outline event {kind}");
        };
        draft.update(|draft| {
            if let Some(draft) = draft {
                draft.apply(event);
            }
        });
    });
    begin_zone_draft(on_event.as_ref().unchecked_ref());
    let on_event = StoredValue::new_local(on_event);
    // A memo of what the map needs: typing a name must not touch the points.
    let on_map = draft_memo(draft, |draft| {
        json!({
            "points": draft.points(),
            "selected": draft.selected_point(),
            "clicks_add_points": draft.map_clicks_add_points(),
            "is_locked": draft.is_saving(),
        })
        .to_string()
    });
    Effect::new(move |_| {
        if let Some(on_map) = on_map.get() {
            show_zone_draft(&on_map);
        }
    });
    // After the panel has its size: the outline is put into the part of the map left free.
    request_animation_frame(fit_map_to_zone_draft);
    on_cleanup(move || {
        end_zone_draft();
        on_event.dispose();
    });
}

/// Not in a field: there Escape closes a list or drops a suggestion, and must not drop the drawing.
fn is_escape_from_drawing(event: &ev::KeyboardEvent) -> bool {
    if event.key() != "Escape" || event.default_prevented() {
        return false;
    }
    let target = event.target().and_then(|target| target.dyn_into::<web_sys::Element>().ok());
    target.is_some_and(|element| match element.tag_name().as_str() {
        "BODY" => true,
        "INPUT" | "SELECT" | "TEXTAREA" => false,
        _ => element.closest(WORKSPACE_SELECTOR).is_ok_and(|workspace| workspace.is_some()),
    })
}

/// A save disables the control that had the focus, which leaves the keyboard nowhere.
fn focus_if_lost(panel: &web_sys::HtmlElement) {
    let active = web_sys::window().and_then(|window| window.document()).and_then(|document| document.active_element());
    if active.is_none_or(|element| element.tag_name() == "BODY") {
        let _ = panel.focus();
    }
}

#[component]
fn OpenZoneEditor() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let draft = state.zone_draft;
    connect_map(draft);

    let is_saving = Memo::new(move |_| draft.with(|draft| draft.as_ref().is_some_and(ZoneDraft::is_saving)));
    let cancel = move || {
        // A save that is under way cannot be taken back.
        if !is_saving.get_untracked() {
            let zone_id = draft.with_untracked(|draft| match draft.as_ref().map(ZoneDraft::purpose) {
                Some(ZoneDraftPurpose::Reshape { zone_id, .. }) => Some(zone_id.clone()),
                _ => None,
            });
            draft.set(None);
            focus_zones_pane(zone_id);
        }
    };
    let escape = window_event_listener(ev::keydown, move |event| {
        if !is_escape_from_drawing(&event) {
            return;
        }
        let was_asking = draft.with_untracked(|draft| {
            draft.as_ref().is_some_and(|draft| matches!(draft.step(), SaveStep::NeedsConfirmation(_)))
        });
        if was_asking {
            back_to_drawing(draft);
        } else {
            cancel();
        }
    });
    on_cleanup(move || escape.remove());

    // Not a field: on a phone that would open the keyboard over the map.
    let panel = NodeRef::<leptos::html::Section>::new();
    Effect::new(move |_| {
        if let Some(panel) = panel.get() {
            let _ = panel.focus();
        }
    });
    Effect::new(move |was_saving: Option<bool>| {
        let is_saving = is_saving.get();
        if let Some(panel) = panel.get_untracked().filter(|_| was_saving == Some(true) && !is_saving) {
            request_animation_frame(move || focus_if_lost(&panel));
        }
        is_saving
    });

    let is_new = draft.with_untracked(|draft| draft.as_ref().is_some_and(|draft| draft.new_zone_details().is_some()));
    let title = draft.with_untracked(|draft| match draft.as_ref().map(ZoneDraft::purpose) {
        Some(ZoneDraftPurpose::Reshape { name, .. }) => format!("Outline of {name}"),
        _ => "New zone".to_string(),
    });
    let outline_text = draft_memo(draft, |draft| {
        let count = draft.points().len();
        let verdict = outline_problem(draft.points()).unwrap_or_else(|| "The outline can be saved.".to_string());
        format!("{count} {}. {verdict}", if count == 1 { "point" } else { "points" })
    });
    let selected_point = draft_memo(draft, ZoneDraft::selected_point);
    let offer = draft_memo(draft, ZoneDraft::offer);
    let problem = draft_memo(draft, |draft| draft.problem().map(str::to_string));
    let question = draft_memo(draft, |draft| match draft.step() {
        SaveStep::NeedsConfirmation(sentences) => Some(sentences.clone()),
        _ => None,
    });
    let clicks_add_points = draft_memo(draft, ZoneDraft::map_clicks_add_points);
    let remove_selected = move |_| {
        draft.update(|draft| {
            if let Some((draft, index)) = draft.as_mut().and_then(|draft| draft.selected_point().map(|index| (draft, index))) {
                draft.apply(OutlineEvent::Remove(index));
            }
        });
    };
    let save_state = state.clone();
    let offer_state = state.clone();
    let take_offer = Callback::new(move |()| take_save_offer(&offer_state));
    let save = Callback::new(move |()| save_zone_draft(&save_state));

    let label = title.clone();

    view! {
        <section class="zone-editor" node_ref=panel tabindex="-1" aria-label=label>
            <h2 class="zone-editor-title">{title}</h2>
            {is_new.then(|| view! {
                <fieldset class="zone-editor-new" disabled=move || is_saving.get()>
                    <NewZoneFields draft on_submit=save />
                    <StarterSquareRow draft />
                </fieldset>
            })}
            <p class="zone-editor-hint">
                {move || if clicks_add_points.get() == Some(true) {
                    "Click or tap the map to place points. Drag a point to move it, or choose + on a side to add one there."
                } else {
                    "Drag a point to move it. Choose + on a side to add a point. Select a point to remove it."
                }}
                <span class="zone-editor-keyboard-hint">" On a focused point: arrow keys move it, Delete removes it."</span>
            </p>
            <p class="zone-editor-state" role="status">{move || outline_text.get()}</p>
            {move || problem.get().flatten().map(|problem| view! { <p class="zone-editor-problem" role="alert">{problem}</p> })}
            {move || offer.get().flatten().map(|offer| view! {
                <button type="button" class="btn-sm" on:click=move |_| take_offer.run(())>
                    {match offer {
                        SaveOffer::SaveAsAnotherZone => "Save as another zone",
                        SaveOffer::CreateAgain => "Create it again",
                    }}
                </button>
            })}
            <div class="zone-editor-actions">
                {move || if let Some(sentences) = question.get().flatten() {
                    view! {
                        <UseQuestion draft sentences save />
                    }.into_any()
                } else {
                    view! {
                        <button
                            type="button"
                            class="btn-sm"
                            disabled=move || is_saving.get() || selected_point.get().flatten().is_none()
                            on:click=remove_selected
                        >
                            {move || match selected_point.get().flatten() {
                                Some(index) => format!("Remove point {}", index + 1),
                                None => "Remove point".to_string(),
                            }}
                        </button>
                        <span class="zone-editor-spacer"></span>
                        <button type="button" class="btn-sm" disabled=move || is_saving.get() on:click=move |_| cancel()>"Cancel"</button>
                        // With `form` it is what Enter in a field of the form presses.
                        <button
                            type=if is_new { "submit" } else { "button" }
                            form=is_new.then_some(NEW_ZONE_FORM_ID)
                            class="btn-sm active"
                            disabled=move || is_saving.get()
                            on:click=move |_| if !is_new { save.run(()) }
                        >
                            {move || match (is_saving.get(), is_new) {
                                (true, _) => "Saving…",
                                (false, true) => "Save zone",
                                (false, false) => "Save outline",
                            }}
                        </button>
                    }.into_any()
                }}
            </div>
        </section>
    }
}

fn back_to_drawing(draft: RwSignal<Option<ZoneDraft>>) {
    draft.update(|draft| {
        if let Some(draft) = draft {
            draft.back_to_drawing();
        }
    });
}

/// Something depends on the zone as it is now.
#[component]
fn UseQuestion(draft: RwSignal<Option<ZoneDraft>>, sentences: Vec<UsageSentence>, save: Callback<()>) -> impl IntoView {
    // The safe answer gets the focus.
    let back_button = NodeRef::<leptos::html::Button>::new();
    Effect::new(move |_| {
        if let Some(button) = back_button.get() {
            let _ = button.focus();
        }
    });
    view! {
        <div class="zone-editor-question" role="alert">
            <strong>"Save the new outline?"</strong>
            <UsageList sentences />
        </div>
        <button type="button" class="btn-sm btn-sm--danger" on:click=move |_| save.run(())>"Save new outline"</button>
        <button type="button" class="btn-sm" node_ref=back_button on:click=move |_| back_to_drawing(draft)>"Back to drawing"</button>
    }
}

#[component]
fn NewZoneFields(draft: RwSignal<Option<ZoneDraft>>, on_submit: Callback<()>) -> impl IntoView {
    let details = draft_memo(draft, |draft| draft.new_zone_details().cloned());
    let read = move |field: fn(&NewZoneDetails) -> &String| {
        move || details.with(|details| details.as_ref().and_then(Option::as_ref).map(|details| field(details).clone()))
    };
    let edit = move |change: fn(&mut NewZoneDetails, String), value: String| {
        draft.update(|draft| {
            if let Some(draft) = draft {
                draft.edit_details(|details| change(details, value));
            }
        });
    };
    let chosen_type = read(|details| &details.zone_type);
    let type_effect = move || {
        let chosen = chosen_type()?;
        ZONE_TYPES.iter().find(|(value, _, _)| *value == chosen).map(|(_, _, effect)| *effect)
    };
    view! {
        <form
            id=NEW_ZONE_FORM_ID
            class="zone-editor-fields"
            on:submit=move |event| {
                event.prevent_default();
                on_submit.run(());
            }
        >
            <label class="zone-editor-field">
                <span>"Name"</span>
                <input
                    type="text"
                    autocomplete="off"
                    prop:value=read(|details| &details.name)
                    on:input=move |event| edit(|details, name| details.name = name, event_target_value(&event))
                />
            </label>
            <label class="zone-editor-field">
                <span>"Type"</span>
                <select
                    prop:value=read(|details| &details.zone_type)
                    on:change=move |event| edit(|details, zone_type| details.zone_type = zone_type, event_target_value(&event))
                >
                    {ZONE_TYPES.map(|(value, name, _)| view! { <option value=value>{name}</option> })}
                </select>
            </label>
            <small class="zone-editor-type-effect">{type_effect}</small>
            <details class="zone-editor-id">
                <summary>"ID"</summary>
                <label class="zone-editor-field">
                    <span>"ID, by which rules and settings name the zone"</span>
                    <input
                        type="text"
                        autocomplete="off"
                        autocapitalize="none"
                        prop:value=read(|details| &details.id)
                        on:input=move |event| edit(|details, id| details.id = id, event_target_value(&event))
                    />
                </label>
            </details>
        </form>
    }
}

//! The name of a zone, edited in its row.

use super::save::show_saved_zone;
use crate::api::{send_changed_zone, stored_zones_for, ChangeProblem, UnansweredSaves, ZoneChange};
use crate::state::{AppState, ZoneSpec};
use leptos::prelude::*;
use leptos::task::spawn_local;

#[derive(Clone, Debug, PartialEq)]
struct RenameDraft {
    /// The name when the edit began; the server may hold another by now.
    known_name: String,
    typed_name: String,
    is_saving: bool,
    problem: Option<String>,
    unanswered: UnansweredSaves,
}

/// Kept by the row, outside the part that closes, so that selecting something else
/// does not lose what was typed.
#[derive(Clone, Copy)]
pub struct ZoneRename(RwSignal<Option<RenameDraft>>);

impl ZoneRename {
    pub fn new() -> Self {
        Self(RwSignal::new(None))
    }

    pub fn begin(self, name: String) {
        self.0.set(Some(RenameDraft {
            known_name: name.clone(),
            typed_name: name,
            is_saving: false,
            problem: None,
            unanswered: UnansweredSaves::default(),
        }));
    }

    pub fn is_open(self) -> bool {
        self.0.with(Option::is_some)
    }

    fn update(self, update: impl FnOnce(&mut RenameDraft)) {
        // The row may be gone after a request.
        let _ = self.0.try_update(|draft| {
            if let Some(draft) = draft {
                update(draft);
            }
        });
    }

    fn fail(self, problem: String) {
        self.update(|draft| {
            draft.is_saving = false;
            draft.problem = Some(problem);
        });
    }
}

/// Answers with the zone as saved.
async fn store_new_name(rename: ZoneRename, change: &ZoneChange) -> Result<ZoneSpec, ChangeProblem> {
    let zone = change.applied_to(&stored_zones_for(change).await?)?;
    let answer = send_changed_zone(change, &zone).await;
    if let Err(ChangeProblem::NotAnswered(_)) = &answer {
        rename.update(|draft| draft.unanswered.sent.push(zone.clone()));
    }
    answer.map(|()| zone)
}

#[component]
pub fn RenameForm(zone: Memo<ZoneSpec>, rename: ZoneRename, on_closed: Callback<()>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let read = move |field: fn(&RenameDraft) -> Option<String>| move || rename.0.with(|draft| draft.as_ref().and_then(field));
    let is_saving = move || rename.0.with(|draft| draft.as_ref().is_some_and(|draft| draft.is_saving));
    let close = move || {
        let _ = rename.0.try_set(None);
        on_closed.run(());
    };
    let save = move || {
        let Some(draft) = rename.0.get_untracked().filter(|draft| !draft.is_saving) else { return };
        let new_name = draft.typed_name.trim().to_string();
        if new_name.is_empty() {
            return rename.fail("Enter a name.".to_string());
        }
        // After a save without an answer the server may hold another name.
        if new_name == draft.known_name && draft.unanswered.sent.is_empty() {
            return close();
        }
        rename.update(|draft| {
            draft.is_saving = true;
            draft.problem = None;
        });
        let zone_id = zone.with_untracked(|zone| zone.id.clone());
        let change = ZoneChange::Rename { zone_id, known_name: draft.known_name, new_name, unanswered: draft.unanswered };
        let state = state.clone();
        spawn_local(async move {
            match store_new_name(rename, &change).await {
                Ok(saved) => {
                    close();
                    show_saved_zone(&state, saved);
                }
                Err(
                    ChangeProblem::NotSaved(reason)
                    | ChangeProblem::NotAnswered(reason)
                    | ChangeProblem::AskFirst { reason, .. },
                ) => rename.fail(reason),
                Err(ChangeProblem::ChangedElsewhere { reason, stored }) => {
                    rename.update(|draft| draft.known_name = stored.name.clone());
                    rename.fail(reason);
                }
            }
        });
    };

    let name_input = NodeRef::<leptos::html::Input>::new();
    Effect::new(move |_| {
        if let Some(input) = name_input.get() {
            // The old name must be in the field first: setting it takes the selection away.
            request_animation_frame(move || {
                let _ = input.focus();
                input.select();
            });
        }
    });

    view! {
        <form
            class="zone-row-form"
            on:submit=move |event| {
                event.prevent_default();
                save();
            }
            on:keydown=move |event| {
                if event.key() == "Escape" && !is_saving() {
                    event.prevent_default();
                    close();
                }
            }
        >
            <label class="zone-editor-field">
                <span>"New name"</span>
                <input
                    type="text"
                    autocomplete="off"
                    node_ref=name_input
                    readonly=is_saving
                    prop:value=read(|draft| Some(draft.typed_name.clone()))
                    on:input=move |event| {
                        let typed_name = event_target_value(&event);
                        rename.update(|draft| {
                            draft.typed_name = typed_name;
                            draft.problem = None;
                        });
                    }
                />
            </label>
            <div class="row-actions">
                <button type="submit" class="btn-sm active" disabled=is_saving>
                    {move || if is_saving() { "Saving…" } else { "Save name" }}
                </button>
                <button type="button" class="btn-sm" disabled=is_saving on:click=move |_| close()>"Cancel"</button>
            </div>
            {move || read(|draft| draft.problem.clone())().map(|problem| view! { <p class="row-error" role="alert">{problem}</p> })}
        </form>
    }
}

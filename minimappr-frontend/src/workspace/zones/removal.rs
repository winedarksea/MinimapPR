//! Deleting a zone: the question, what depends on it, and the server's refusal.

use super::save::focus_zones_pane;
use super::usage::{check_usage, PlannedChange, UsageList, UsageSentence};
use crate::api::{delete_zone, refresh_zones};
use crate::state::{AppState, CopItemKind, CopSelection, ZoneSpec};
use leptos::prelude::*;
use leptos::task::spawn_local;

#[derive(Clone, Debug, Default, PartialEq)]
enum RemovalStep {
    #[default]
    NotAsked,
    /// `None` until the uses are known.
    Asking(Option<Vec<UsageSentence>>),
    Deleting(Vec<UsageSentence>),
}

/// Kept by the row, outside the part that closes.
#[derive(Clone, Copy)]
pub struct ZoneRemoval {
    step: RwSignal<RemovalStep>,
    refusal: RwSignal<Option<String>>,
}

impl ZoneRemoval {
    pub fn new() -> Self {
        Self { step: RwSignal::new(RemovalStep::NotAsked), refusal: RwSignal::new(None) }
    }

    pub fn is_open(self) -> bool {
        self.step.with(|step| *step != RemovalStep::NotAsked)
    }

    pub fn refusal(self) -> Option<String> {
        self.refusal.get()
    }

    pub fn ask(self, zone_id: String) {
        self.refusal.set(None);
        self.step.set(RemovalStep::Asking(None));
        spawn_local(async move {
            let sentences = check_usage(&zone_id, PlannedChange::Delete).await;
            let _ = self.step.try_update(|step| {
                if *step == RemovalStep::Asking(None) {
                    *step = RemovalStep::Asking(Some(sentences));
                }
            });
        });
    }

    fn confirm(self, state: AppState, zone_id: String) {
        let RemovalStep::Asking(Some(confirmed)) = self.step.get_untracked() else { return };
        self.step.set(RemovalStep::Deleting(confirmed.clone()));
        spawn_local(async move {
            // The question may have been open for long; a camera may depend on the zone by now.
            let sentences = check_usage(&zone_id, PlannedChange::Delete).await;
            if sentences != confirmed {
                let _ = self.step.try_set(RemovalStep::Asking(Some(sentences)));
                let _ = self.refusal.try_set(Some("Not deleted yet: what depends on it has changed. Read it again.".to_string()));
                return;
            }
            match delete_zone(&zone_id).await {
                Ok(()) => {
                    let is_selected = state.selected_cop_item.get_untracked()
                        == Some(CopSelection::new(CopItemKind::Zone, zone_id.clone()));
                    if is_selected {
                        state.clear_cop_selection();
                    }
                    state.zones.update(|zones| zones.retain(|zone| zone.id != zone_id));
                    focus_zones_pane(None);
                }
                Err(reason) => {
                    let _ = self.step.try_set(RemovalStep::NotAsked);
                    let _ = self.refusal.try_set(Some(format!("Not deleted: {reason}")));
                }
            }
            // Also after a refusal: the zone may have been deleted by someone else.
            refresh_zones(&state).await;
        });
    }
}

#[component]
pub fn RemovalQuestion(zone: Memo<ZoneSpec>, removal: ZoneRemoval, on_closed: Callback<()>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let step = removal.step;
    let sentences = Memo::new(move |_| step.with(|step| match step {
        RemovalStep::Asking(sentences) => sentences.clone(),
        RemovalStep::Deleting(sentences) => Some(sentences.clone()),
        RemovalStep::NotAsked => None,
    }));
    let is_deleting = Memo::new(move |_| step.with(|step| matches!(step, RemovalStep::Deleting(_))));
    let may_confirm = move || step.with(|step| matches!(step, RemovalStep::Asking(Some(_))));
    let close = move || {
        removal.refusal.set(None);
        step.set(RemovalStep::NotAsked);
        on_closed.run(());
    };
    let confirm = move |_| removal.confirm(state.clone(), zone.with_untracked(|zone| zone.id.clone()));
    let name = move || zone.with(|zone| zone.name.clone());

    // The safe answer gets the focus.
    let keep_button = NodeRef::<leptos::html::Button>::new();
    Effect::new(move |_| {
        if let Some(button) = keep_button.get() {
            let _ = button.focus();
        }
    });

    // The uses arrive after the question opened, and push it out of the small pane.
    let question = NodeRef::<leptos::html::Div>::new();
    Effect::new(move |_| {
        if let (Some(question), Some(_)) = (question.get(), sentences.get()) {
            request_animation_frame(move || question.scroll_into_view());
        }
    });

    view! {
        <div
            class="zone-row-form zone-removal-question"
            node_ref=question
            role="group"
            aria-label=move || format!("Delete zone {}?", name())
            on:keydown=move |event| {
                if event.key() == "Escape" && !is_deleting.get_untracked() {
                    event.prevent_default();
                    close();
                }
            }
        >
            <strong>{move || format!("Delete the zone “{}”?", name())}</strong>
            <div aria-live="polite">
                {move || match sentences.get() {
                    None => view! { <p class="muted">"Checking what uses it…"</p> }.into_any(),
                    Some(sentences) if sentences.is_empty() => {
                        view! { <p>"No alert rule, camera or speech setting uses it."</p> }.into_any()
                    }
                    Some(sentences) => view! { <UsageList sentences /> }.into_any(),
                }}
            </div>
            <div class="row-actions">
                <button type="button" class="btn-sm btn-sm--danger" disabled=move || !may_confirm() on:click=confirm>
                    {move || if is_deleting.get() { "Deleting…" } else { "Delete zone" }}
                </button>
                <button type="button" class="btn-sm" node_ref=keep_button disabled=move || is_deleting.get() on:click=move |_| close()>
                    "Keep it"
                </button>
            </div>
        </div>
    }
}

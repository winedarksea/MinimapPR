//! The review form of one detection: label, category, notes, training choice and decision.
//!
//! It shows and sends the draft in `state.review_drafts` and never reads the page's elements.
//! Whoever shows it loads the record into that store (`detection_record`) and may listen for
//! the outcome of a save.

use super::label_suggestions::{suggested_category_for_label, LabelSuggestionSignals};
use super::review_request::{stored_review_text, training_choice_explanation, ReviewDecision};
use super::review_save::{save_review, ReviewSaveOutcome};
use super::review_state_badge::ReviewStateBadge;
use crate::state::review_drafts::{ReviewDraft, ReviewDraftStatus, TrainingUse};
use crate::state::{AppState, ReviewState};
use leptos::prelude::*;

const TRAINING_CHOICES: [(TrainingUse, &str, &str); 3] = [
    (TrainingUse::NotIncluded, "none", "Do not include"),
    (TrainingUse::PositiveExample, "positive", "Positive example"),
    (TrainingUse::NegativeExample, "negative", "Negative / background example"),
];

#[component]
pub fn DetectionReviewForm(
    detection_id: String,
    /// Makes this form's element ids its own.
    element_id_prefix: String,
    on_reload_requested: Callback<()>,
    on_outcome: Option<Callback<ReviewSaveOutcome>>,
) -> impl IntoView {
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let badge_detection_id = detection_id.clone();
    let id = StoredValue::new(detection_id);
    let datalist_id = format!("{element_id_prefix}-review-label-options");
    let label_input = NodeRef::<leptos::html::Input>::new();

    let known_labels = LabelSuggestionSignals::new();
    known_labels.load();

    let draft = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.draft(id).cloned())));
    let saved = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.saved(id).cloned())));
    let status = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.status(id))));
    let load_error =
        Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.load_error(id).map(str::to_string))));

    let is_loaded = move || draft.with(Option::is_some);
    let is_saving = move || status.get() == ReviewDraftStatus::Saving;
    let cannot_send = move |decision: ReviewDecision| {
        load_error.with(Option::is_some)
            || !draft.with(|draft| draft.as_ref().is_some_and(|draft| decision.is_possible_for(draft)))
    };
    let shown_label = move || draft.with(|draft| draft.as_ref().map(|draft| draft.label.clone()).unwrap_or_default());
    let shown_category =
        move || draft.with(|draft| draft.as_ref().map(|draft| draft.category.clone()).unwrap_or_default());
    let shown_notes = move || draft.with(|draft| draft.as_ref().map(|draft| draft.notes.clone()).unwrap_or_default());
    let shown_training_use =
        move || draft.with(|draft| draft.as_ref().map(|draft| draft.training_use).unwrap_or_default());

    let was_just_saved = RwSignal::new(false);
    let edit = move |change: &dyn Fn(&mut ReviewDraft)| {
        was_just_saved.set(false);
        drafts.update(|drafts| {
            id.with_value(|id| drafts.edit(id, change));
        });
    };
    let set_label = move |label: String| {
        let known_category =
            known_labels.suggestions.with_untracked(|labels| suggested_category_for_label(labels, &label));
        edit(&|draft| {
            draft.label = label.clone();
            if let Some(category) = &known_category {
                draft.category = category.clone();
            }
        });
    };
    let submit = move |decision: ReviewDecision| {
        save_review(drafts, id.get_value(), decision, was_just_saved, on_outcome);
    };
    // A correction needs another label than the model's; without one, ask for it.
    let correct = move || {
        let is_model_label = saved.with_untracked(|saved| {
            let model_label = saved.as_ref().and_then(|saved| saved.label.as_deref()).unwrap_or_default();
            draft.with_untracked(|draft| {
                draft.as_ref().is_none_or(|draft| ["", model_label].contains(&draft.label.trim()))
            })
        });
        if !is_model_label {
            submit(ReviewDecision::Confirm);
        } else if let Some(input) = label_input.get_untracked() {
            let _ = input.focus();
            input.select();
        }
    };

    view! {
        <aside class="audio-meta detection-review-card">
            <div class="detection-review-header">
                <h3>"Review"</h3>
                <ReviewStateBadge detection_id=badge_detection_id />
            </div>
            {move || load_error.get().map(|reason| view! {
                <div class="daily-error" role="alert">
                    {format!("The detection could not be loaded: {reason}. Nothing can be saved until it is.")}
                    " "
                    <button type="button" class="btn-sm" on:click=move |_| on_reload_requested.run(())>
                        "Try again"
                    </button>
                </div>
            })}
            <div class="detection-review-grid">
                <label>
                    <span>"Label"</span>
                    <input
                        node_ref=label_input
                        list=datalist_id.clone()
                        type="text"
                        disabled=move || !is_loaded()
                        prop:value=shown_label
                        on:input=move |event| set_label(event_target_value(&event))
                    />
                </label>
                <label>
                    <span>"Known label"</span>
                    <select
                        disabled=move || !is_loaded()
                        on:change=move |event| set_label(event_target_value(&event))
                    >
                        // Each option follows the draft itself: a value set on the select is lost
                        // when it arrives before the options.
                        <option
                            value=""
                            disabled=true
                            prop:selected=move || {
                                let label = shown_label();
                                !known_labels.suggestions.with(|labels| labels.iter().any(|known| known.name == label))
                            }
                        >
                            "Select a known label…"
                        </option>
                        {move || known_labels.suggestions.get().into_iter().map(|suggestion| {
                            let label = suggestion.name;
                            let category = suggestion.category.unwrap_or_else(|| "unknown".to_string());
                            let display = match suggestion.count {
                                Some(count) => format!("{label} — {category} · {count}"),
                                None => format!("{label} — {category}"),
                            };
                            let option_label = label.clone();
                            view! {
                                <option value=label prop:selected=move || shown_label() == option_label>
                                    {display}
                                </option>
                            }
                        }).collect_view()}
                    </select>
                </label>
                {move || known_labels.load_error.get().map(|reason| view! {
                    <div class="daily-error" role="status">
                        {format!("Known labels could not be loaded: {reason}. You can still type a label.")}
                        " "
                        <button type="button" class="btn-sm" on:click=move |_| known_labels.load()>
                            "Load labels again"
                        </button>
                    </div>
                })}
                <label>
                    <span>"Category"</span>
                    <input
                        type="text"
                        disabled=move || !is_loaded()
                        prop:value=shown_category
                        on:input=move |event| {
                            let category = event_target_value(&event);
                            edit(&|draft| draft.category = category.clone());
                        }
                    />
                </label>
                <datalist id=datalist_id>
                    {move || known_labels.suggestions.get().into_iter().map(|suggestion| {
                        let label = suggestion.name;
                        let category = suggestion.category.unwrap_or_else(|| "unknown".to_string());
                        let display = match suggestion.count {
                            Some(count) => format!("{category} · {count}"),
                            None => category,
                        };
                        view! { <option value=label label=display></option> }
                    }).collect_view()}
                </datalist>
                <label class="detection-review-notes">
                    <span>"Notes"</span>
                    <textarea
                        disabled=move || !is_loaded()
                        prop:value=shown_notes
                        on:input=move |event| {
                            let notes = event_target_value(&event);
                            edit(&|draft| draft.notes = notes.clone());
                        }
                    ></textarea>
                </label>
                <label class="review-training-toggle">
                    <span>"Training dataset"</span>
                    <select
                        disabled=move || !is_loaded()
                        on:change=move |event| {
                            let chosen = event_target_value(&event);
                            if let Some((training_use, ..)) =
                                TRAINING_CHOICES.iter().find(|(_, value, _)| *value == chosen)
                            {
                                edit(&|draft| draft.training_use = *training_use);
                            }
                        }
                    >
                        {TRAINING_CHOICES.map(|(training_use, value, text)| view! {
                            <option value=value prop:selected=move || shown_training_use() == training_use>
                                {text}
                            </option>
                        }).collect_view()}
                    </select>
                </label>
                {move || {
                    let has_stored_clip = saved.with(|saved| saved.as_ref().is_some_and(|saved| saved.promote_to_training));
                    training_choice_explanation(shown_training_use(), has_stored_clip)
                        .map(|text| view! { <p class="muted detection-review-explanation">{text}</p> })
                }}
            </div>
            // `aria-disabled` while saving: a disabled button would lose the keyboard focus, and
            // the store refuses a second save anyway.
            <div class="detection-review-actions">
                <button
                    type="button"
                    class="btn-sm btn-primary"
                    title="The call is what the label above says"
                    disabled=move || cannot_send(ReviewDecision::Confirm)
                    aria-disabled=move || is_saving().to_string()
                    on:click=move |_| submit(ReviewDecision::Confirm)
                >
                    "Confirm"
                </button>
                <button
                    type="button"
                    class="btn-sm"
                    title="Save the changed label as confirmed; goes to the label first when it is still the model's"
                    disabled=move || cannot_send(ReviewDecision::Reject)
                    aria-disabled=move || is_saving().to_string()
                    on:click=move |_| correct()
                >
                    "Correct"
                </button>
                <button
                    type="button"
                    class="btn-sm btn-danger"
                    title="The model was wrong; stores no label"
                    disabled=move || cannot_send(ReviewDecision::Reject)
                    aria-disabled=move || is_saving().to_string()
                    on:click=move |_| submit(ReviewDecision::Reject)
                >
                    "Reject"
                </button>
                <button
                    type="button"
                    class="btn-sm"
                    title="Keep label and notes, decide later"
                    disabled=move || cannot_send(ReviewDecision::LeaveUnreviewed)
                    aria-disabled=move || is_saving().to_string()
                    on:click=move |_| submit(ReviewDecision::LeaveUnreviewed)
                >
                    "Save unconfirmed"
                </button>
            </div>
            <div role="status" class="detection-review-explanation">
                {move || was_just_saved.get().then_some("Review saved. ")}
                {move || saved.with(|saved| saved.as_ref().map(stored_review_text))}
                " "
                {move || match status.get() {
                    ReviewDraftStatus::NotLoaded { load_error: None } => "Loading the review…",
                    ReviewDraftStatus::Saving => "Saving…",
                    ReviewDraftStatus::Dirty
                        if saved.with(|saved| {
                            saved.as_ref().is_some_and(|saved| saved.review_state == ReviewState::Rejected)
                        }) => "Unsaved changes. A rejection stores no label.",
                    ReviewDraftStatus::Dirty => "Unsaved changes.",
                    ReviewDraftStatus::NotLoaded { .. }
                    | ReviewDraftStatus::Loaded
                    | ReviewDraftStatus::SaveFailed { .. } => "",
                }}
            </div>
            {move || match status.get() {
                ReviewDraftStatus::SaveFailed { reason } => Some(view! {
                    <div class="daily-error" role="alert">
                        {format!("Not saved: {reason}. What you entered is kept; try again.")}
                    </div>
                }),
                _ => None,
            }}
        </aside>
    }
}

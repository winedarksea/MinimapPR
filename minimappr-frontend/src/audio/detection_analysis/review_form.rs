//! The review form of one detection: label, category, notes, training choice and decision.
//!
//! It shows and sends the draft in `state.review_drafts` and never reads the page's elements.
//! Whoever shows it loads the record into that store (`detection_record`), says how that load
//! stands, and may listen for the outcome of a save.

use super::held_buttons::HeldButtons;
use super::label_suggestions::{suggested_category_for_label, LabelSuggestionSignals};
use super::queue_host::{listen_for_decision_keys, DecisionKey, DecisionKeyHint, ReviewQueueHost};
use super::review_request::{
    missing_clip_text, stored_review_text, training_choice_explanation, ReviewDecision, NOTES_MAX_CHARACTERS,
};
use super::review_save::{save_review, ReviewSaveOutcome};
use super::review_state_badge::ReviewStateBadge;
use super::save_outcome_message::{MessageClosed, SaveOutcomeMessage};
use super::review_status_text::{changed_elsewhere_text, draft_status_text, has_decision_text, save_outcome_text};
use crate::state::review_drafts::{ReviewDraft, ReviewDraftStatus, TrainingUse};
use crate::state::{AppState, ReviewState};
use leptos::prelude::*;

const TRAINING_CHOICES: [(TrainingUse, &str, &str); 3] = [
    (TrainingUse::NotIncluded, "none", "Do not include"),
    (TrainingUse::PositiveExample, "positive", "Positive example"),
    (TrainingUse::NegativeExample, "negative", "Negative / background example"),
];

/// The load made for the form now shown. The store may hold the review from an earlier one, but
/// sending that before this load has answered could erase what somebody else wrote since.
#[derive(Clone, Debug, PartialEq)]
pub enum ReviewRecordLoad {
    Loading,
    Failed { reason: String },
    Loaded,
}

#[component]
pub fn DetectionReviewForm(
    detection_id: String,
    /// Makes this form's element ids its own.
    element_id_prefix: String,
    #[prop(into)] record_load: Signal<ReviewRecordLoad>,
    /// Known to have none; the server then refuses to make it a training example.
    #[prop(into)] has_no_clip: Signal<bool>,
    on_reload_requested: Callback<()>,
    on_outcome: Option<Callback<ReviewSaveOutcome>>,
    queue_host: Option<ReviewQueueHost>,
) -> impl IntoView {
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let badge_detection_id = detection_id.clone();
    let id = StoredValue::new(detection_id);
    let datalist_id = format!("{element_id_prefix}-review-label-options");
    let decision_buttons = NodeRef::<leptos::html::Div>::new();
    let decision_bar = NodeRef::<leptos::html::Div>::new();
    let label_input = NodeRef::<leptos::html::Input>::new();

    let known_labels = LabelSuggestionSignals::new();
    known_labels.load();

    let draft = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.draft(id).cloned())));
    let saved = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.saved(id).cloned())));
    let status = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.status(id))));
    let unsaved_fields = Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.unsaved_fields(id))));
    let changed_elsewhere =
        Memo::new(move |_| drafts.with(|drafts| id.with_value(|id| drafts.fields_changed_elsewhere(id))));

    let load_failure = move || {
        record_load.with(|load| match load {
            ReviewRecordLoad::Failed { reason } => Some(reason.clone()),
            ReviewRecordLoad::Loading | ReviewRecordLoad::Loaded => None,
        })
    };
    let is_loaded = move || draft.with(Option::is_some);
    let is_saving = move || status.get() == ReviewDraftStatus::Saving;
    let shown_training_use =
        move || draft.with(|draft| draft.as_ref().map(|draft| draft.training_use).unwrap_or_default());
    let asks_for_a_missing_clip = move || has_no_clip.get() && shown_training_use() != TrainingUse::NotIncluded;
    let cannot_send = move |decision: ReviewDecision| {
        queue_host.is_some_and(|host| !host.may_decide.get())
            || record_load.with(|load| *load != ReviewRecordLoad::Loaded)
            || !draft.with(|draft| draft.as_ref().is_some_and(|draft| decision.is_possible_for(draft)))
            || (decision == ReviewDecision::Confirm && asks_for_a_missing_clip())
    };
    // Possible with an empty label: it then asks for one.
    let cannot_correct = move || cannot_send(ReviewDecision::Reject) || asks_for_a_missing_clip();
    let is_message_closed = RwSignal::new(false);
    let save_outcome = Memo::new(move |_| {
        save_outcome_text(&status.get(), unsaved_fields.with(|fields| !fields.is_empty()))
    });
    // Another outcome is told even after the last one was closed.
    Effect::new(move |_| {
        status.track();
        is_message_closed.set(false);
    });
    let is_message_open = Memo::new(move |_| save_outcome.with(Option::is_some) && !is_message_closed.get());
    let focus_decision_buttons = move || {
        if let Some(buttons) = decision_buttons.get_untracked() {
            // They are in view as far as they were; the page must not jump.
            let options = web_sys::FocusOptions::new();
            options.set_prevent_scroll(true);
            let _ = buttons.focus_with_options(&options);
        }
    };
    let shown_label = move || draft.with(|draft| draft.as_ref().map(|draft| draft.label.clone()).unwrap_or_default());
    let shown_category =
        move || draft.with(|draft| draft.as_ref().map(|draft| draft.category.clone()).unwrap_or_default());
    let shown_notes = move || draft.with(|draft| draft.as_ref().map(|draft| draft.notes.clone()).unwrap_or_default());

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
    let stored_decision = Memo::new(move |_| {
        saved.with(|saved| {
            let saved = saved.as_ref()?;
            matches!(saved.review_state, ReviewState::Confirmed | ReviewState::Rejected)
                .then_some((saved.review_state, saved.review_updated_ns))
        })
    });
    // The time of the stored decision that may be replaced here: made in this form, or released
    // with "Change decision". A newer one from elsewhere is locked again.
    let changeable_decision_ns = RwSignal::new(None::<Option<i64>>);
    let is_decision_locked = Memo::new(move |_| {
        stored_decision.get().is_some_and(|(_, updated_ns)| changeable_decision_ns.get() != Some(updated_ns))
    });
    let release_decision = move || {
        changeable_decision_ns.set(stored_decision.get_untracked().map(|(_, updated_ns)| updated_ns));
    };
    let clash_text = Memo::new(move |_| {
        let on_server = saved.with(|saved| saved.as_ref().map(ReviewDraft::from_saved))?;
        changed_elsewhere_text(&changed_elsewhere.get(), &on_server)
    });
    let held = HeldButtons::new(Memo::new(move |_| (stored_decision.get(), is_decision_locked.get())), clash_text);
    let on_saved = Callback::new(move |()| {
        held.release();
        was_just_saved.set(true);
        release_decision();
    });
    let looks_disabled = move || (is_saving() || is_decision_locked.get()).to_string();
    let submit = move |decision: ReviewDecision| {
        if !is_decision_locked.get_untracked() {
            held.hold();
            was_just_saved.set(false);
            save_review(drafts, id.get_value(), decision, on_saved, on_outcome);
        }
    };
    // A correction needs another label than the model's; without one, ask for it.
    let correct = move || {
        if is_decision_locked.get_untracked() {
            return;
        }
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
    on_cleanup(move || {
        let detection_id = id.get_value();
        drafts.try_update(|drafts| drafts.leave_refused_decision(&detection_id));
    });
    let is_hosted = queue_host.is_some();
    if let Some(host) = queue_host {
        Effect::new(move |_| {
            if record_load.with(|load| *load == ReviewRecordLoad::Loaded) {
                untrack(|| host.on_record_loaded.run(id.get_value()));
            }
        });
        listen_for_decision_keys(move |key| match key {
            DecisionKey::Skip => host.on_skip.run(()),
            DecisionKey::Confirm if !untrack(|| cannot_send(ReviewDecision::Confirm)) => submit(ReviewDecision::Confirm),
            DecisionKey::Correct if !untrack(cannot_correct) => correct(),
            DecisionKey::Reject if !untrack(|| cannot_send(ReviewDecision::Reject)) => submit(ReviewDecision::Reject),
            DecisionKey::Confirm | DecisionKey::Correct | DecisionKey::Reject => {}
        });
    }

    let decision_notice = move || {
        let (decision, _) = stored_decision.get()?;
        let is_locked = is_decision_locked.get();
        (is_locked || is_hosted).then(|| view! {
            <div class="review-decision-notice" role="note">
                <span>{has_decision_text(decision)}</span>
                {is_locked.then(|| view! {
                    <button
                        type="button"
                        class="btn-sm"
                        disabled=move || record_load.with(|load| *load != ReviewRecordLoad::Loaded)
                        on:click=move |_| {
                            release_decision();
                            // This button goes; the keys and the decision buttons work now.
                            focus_decision_buttons();
                        }
                    >
                        "Change decision"
                    </button>
                })}
                {queue_host.map(|host| view! {
                    <button type="button" class="btn-sm" on:click=move |_| host.on_next.run(())>
                        "Next call"
                    </button>
                })}
            </div>
        })
    };
    let clash_notice = move || {
        clash_text.get().map(|text| view! { <div class="daily-error" role="alert">{text}</div> })
    };

    view! {
        <aside class="audio-meta detection-review-card">
            <div class="detection-review-header">
                <h3>"Review"</h3>
                <ReviewStateBadge detection_id=badge_detection_id />
            </div>
            {move || load_failure().map(|reason| view! {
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
                        maxlength=NOTES_MAX_CHARACTERS.to_string()
                        disabled=move || !is_loaded()
                        prop:value=shown_notes
                        on:input=move |event| {
                            let notes = event_target_value(&event);
                            edit(&|draft| draft.notes = notes.clone());
                        }
                    ></textarea>
                </label>
                // The browser cuts off a longer paste without a word.
                {move || (shown_notes().encode_utf16().count() >= NOTES_MAX_CHARACTERS).then(|| view! {
                    <p class="muted detection-review-explanation">
                        {format!("Notes can have at most {NOTES_MAX_CHARACTERS} characters; anything longer is cut off.")}
                    </p>
                })}
                <label>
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
                            <option
                                value=value
                                disabled=move || training_use != TrainingUse::NotIncluded && has_no_clip.get()
                                prop:selected=move || shown_training_use() == training_use
                            >
                                {text}
                            </option>
                        }).collect_view()}
                    </select>
                </label>
                {move || {
                    if has_no_clip.get() {
                        let text = missing_clip_text(shown_training_use()).to_string();
                        return Some(view! { <p class="muted detection-review-explanation">{text}</p> });
                    }
                    let has_stored_clip = saved.with(|saved| saved.as_ref().is_some_and(|saved| saved.promote_to_training));
                    training_choice_explanation(shown_training_use(), has_stored_clip)
                        .map(|text| view! { <p class="muted detection-review-explanation">{text}</p> })
                }}
            </div>
            <div
                class="detection-review-notices"
                node_ref=held.above
                style:min-height=move || held.least_height_above()
            >
                {move || (!held.has_new_decision.get()).then_some(decision_notice)}
                {move || (!held.has_new_clash.get()).then_some(clash_notice)}
            </div>
            <div class="detection-review-decision" node_ref=decision_bar>
                // Before the buttons, so that Shift+Tab from them leads into it.
                {move || is_message_open.get().then(|| view! {
                    <SaveOutcomeMessage
                        bar=decision_bar
                        contents_changed=Signal::derive(move || {
                            save_outcome.track();
                            changed_elsewhere.track();
                            is_decision_locked.track();
                        })
                        on_close=Callback::new(move |closed| {
                            is_message_closed.set(true);
                            let MessageClosed::ByPerson { had_focus } = closed else { return };
                            if had_focus {
                                focus_decision_buttons();
                            }
                            // While the buttons are locked, what unlocks them is below them.
                            if is_decision_locked.get_untracked() && held.has_new_decision.get_untracked() {
                                held.show_decision_below();
                            }
                        })
                    >
                        <div role="alert">
                            {move || save_outcome.get()}
                            {move || matches!(status.get(), ReviewDraftStatus::SaveUnanswered { .. }).then(|| view! {
                                " "
                                <button type="button" class="btn-sm" on:click=move |_| on_reload_requested.run(())>
                                    "Check"
                                </button>
                            })}
                        </div>
                        {move || held.has_new_clash.get().then_some(clash_notice)}
                        {move || held.has_new_decision.get().then_some(decision_notice)}
                    </SaveOutcomeMessage>
                })}
                // `aria-disabled` while saving, or while the stored decision is locked: a disabled
                // button would lose the keyboard focus. `submit` and the store do nothing then.
                <div
                    class="detection-review-actions"
                    class:is-locked=is_decision_locked
                    role="group"
                    aria-label="Decision"
                    tabindex="-1"
                    node_ref=decision_buttons
                >
                    <button
                        type="button"
                        class="btn-sm btn-primary"
                        title="The call is what the label above says"
                        aria-keyshortcuts=is_hosted.then(|| DecisionKey::Confirm.letter())
                        disabled=move || cannot_send(ReviewDecision::Confirm)
                        aria-disabled=looks_disabled
                        on:click=move |_| submit(ReviewDecision::Confirm)
                    >
                        "Confirm"
                        <DecisionKeyHint is_shown=is_hosted key=DecisionKey::Confirm />
                    </button>
                    <button
                        type="button"
                        class="btn-sm"
                        title="Save the changed label as confirmed; goes to the label first when it is still the model's"
                        aria-keyshortcuts=is_hosted.then(|| DecisionKey::Correct.letter())
                        disabled=cannot_correct
                        aria-disabled=looks_disabled
                        on:click=move |_| correct()
                    >
                        "Correct"
                        <DecisionKeyHint is_shown=is_hosted key=DecisionKey::Correct />
                    </button>
                    <button
                        type="button"
                        class="btn-sm btn-danger"
                        title="The model was wrong; stores no label"
                        aria-keyshortcuts=is_hosted.then(|| DecisionKey::Reject.letter())
                        disabled=move || cannot_send(ReviewDecision::Reject)
                        aria-disabled=looks_disabled
                        on:click=move |_| submit(ReviewDecision::Reject)
                    >
                        "Reject"
                        <DecisionKeyHint is_shown=is_hosted key=DecisionKey::Reject />
                    </button>
                    {queue_host.map(|host| view! {
                        <button
                            type="button"
                            class="btn-sm"
                            title="Go on without a decision; nothing is sent"
                            aria-keyshortcuts=DecisionKey::Skip.letter()
                            on:click=move |_| host.on_skip.run(())
                        >
                            "Skip"
                            <DecisionKeyHint is_shown=true key=DecisionKey::Skip />
                        </button>
                    })}
                    <button
                        type="button"
                        class="btn-sm"
                        title="Keep label and notes, decide later"
                        disabled=move || cannot_send(ReviewDecision::LeaveUnreviewed)
                        aria-disabled=looks_disabled
                        on:click=move |_| submit(ReviewDecision::LeaveUnreviewed)
                    >
                        "Save unconfirmed"
                    </button>
                </div>
            </div>
            <div
                class="detection-review-below"
                node_ref=held.below
                style:min-height=move || held.least_height_below()
            >
                {move || (held.has_new_clash.get() && !is_message_open.get()).then_some(clash_notice)}
                {move || (held.has_new_decision.get() && !is_message_open.get()).then_some(decision_notice)}
                <div role="status" class="detection-review-explanation">
                    {move || is_message_closed.get().then(|| save_outcome.get().map(|text| format!("{text} ")))}
                    {move || was_just_saved.get().then_some("Review saved. ")}
                    {move || saved.with(|saved| saved.as_ref().map(stored_review_text))}
                    " "
                    {move || match record_load.get() {
                        ReviewRecordLoad::Loading => Some("Loading the latest review…".to_string()),
                        ReviewRecordLoad::Failed { .. } => None,
                        ReviewRecordLoad::Loaded => draft_status_text(
                            &status.get(),
                            saved.with(|saved| saved.as_ref().map(|saved| saved.review_state)).unwrap_or_default(),
                            &unsaved_fields.get(),
                            &shown_label(),
                        ),
                    }}
                </div>
            </div>
        </aside>
    }
}

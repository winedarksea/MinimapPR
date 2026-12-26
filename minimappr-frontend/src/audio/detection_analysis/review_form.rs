//! Review form: label, category, notes and training choice, and their save.

use super::detection_record::{review_state_class, Detection};
use super::label_suggestions::{
    load_label_suggestions_into, suggested_category_for_label, LabelSuggestion,
};
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;

fn training_kind_for_review(review_state: &str, selected_kind: &str) -> Option<String> {
    (review_state == "confirmed" && selected_kind != "none").then(|| selected_kind.to_string())
}

fn form_value(id: &str) -> String {
    web_sys::window()
        .and_then(|window| window.document())
        .and_then(|document| document.get_element_by_id(id))
        .and_then(|element| {
            element
                .clone()
                .dyn_into::<web_sys::HtmlInputElement>()
                .ok()
                .map(|input| input.value())
                .or_else(|| {
                    element
                        .dyn_into::<web_sys::HtmlTextAreaElement>()
                        .ok()
                        .map(|input| input.value())
                })
        })
        .unwrap_or_default()
}

#[component]
pub(super) fn DetectionReviewPanel(
    detection_id: String,
    detection: RwSignal<Option<Detection>>,
) -> impl IntoView {
    let label_input_id = format!("review-label-{detection_id}");
    let category_input_id = format!("review-category-{detection_id}");
    let notes_input_id = format!("review-notes-{detection_id}");
    let datalist_id = format!("review-label-options-{detection_id}");

    let label_value = RwSignal::new(String::new());
    let selected_known_label = RwSignal::new(String::new());
    let category_value = RwSignal::new(String::new());
    let notes_value = RwSignal::new(String::new());
    let training_example_kind = RwSignal::new("none".to_string());
    let suggestions = RwSignal::new(Vec::<LabelSuggestion>::new());
    let pending = RwSignal::new(false);
    let review_message = RwSignal::new(None::<String>);
    let review_error = RwSignal::new(None::<String>);
    let label_input_id_for_submit = label_input_id.clone();
    let category_input_id_for_submit = category_input_id.clone();
    let notes_input_id_for_submit = notes_input_id.clone();

    Effect::new(move |_| {
        if let Some(d) = detection.get() {
            label_value.set(
                d.review_label
                    .clone()
                    .or(d.label.clone())
                    .unwrap_or_default(),
            );
            selected_known_label.set(
                d.review_label
                    .clone()
                    .or(d.label.clone())
                    .unwrap_or_default(),
            );
            category_value.set(
                d.review_label_category
                    .clone()
                    .or(d.label_category.clone())
                    .unwrap_or_else(|| "unknown".to_string()),
            );
            notes_value.set(d.review_notes.clone().unwrap_or_default());
            training_example_kind.set(if d.promote_to_training {
                d.training_example_kind
                    .unwrap_or_else(|| "positive".to_string())
            } else {
                "none".to_string()
            });
        }
    });

    Effect::new(move |_| spawn_local(load_label_suggestions_into(suggestions)));

    let submit_review = move |review_state: &'static str, include_label: bool| {
        if pending.get_untracked() {
            return;
        }

        let detection_id = detection_id.clone();
        let label = form_value(&label_input_id_for_submit).trim().to_string();
        let category = form_value(&category_input_id_for_submit).trim().to_string();
        let notes = form_value(&notes_input_id_for_submit).trim().to_string();
        let selected_training_kind = training_example_kind.get_untracked();
        let selected_training_kind =
            training_kind_for_review(review_state, &selected_training_kind);
        let promote = selected_training_kind.is_some();
        let detection = detection;

        let mut payload = serde_json::json!({
            "review_state": review_state,
            "review_notes": if notes.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(notes) },
            "promote_to_training": promote,
        });
        if let Some(training_kind) = selected_training_kind {
            payload["training_example_kind"] = serde_json::Value::String(training_kind);
        }
        if include_label && !label.is_empty() {
            payload["review_label"] = serde_json::Value::String(label);
            payload["review_label_category"] = serde_json::Value::String(if category.is_empty() {
                "unknown".to_string()
            } else {
                category
            });
        } else if review_state == "rejected" {
            payload["review_label"] = serde_json::Value::Null;
            payload["review_label_category"] = serde_json::Value::Null;
        }

        pending.set(true);
        review_error.set(None);
        review_message.set(None);

        spawn_local(async move {
            match crate::api::patch_detection_review(&detection_id, payload).await {
                Ok(value) => match serde_json::from_value::<Detection>(value) {
                    Ok(updated) => {
                        detection.set(Some(updated));
                        review_message.set(Some(if promote {
                            "Review saved; training example stored".to_string()
                        } else {
                            "Review saved".to_string()
                        }));
                    }
                    Err(error) => review_error.set(Some(format!("parse: {error}"))),
                },
                Err(error) => review_error.set(Some(error)),
            }
            pending.set(false);
        });
    };

    let save_unconfirmed_review = {
        let submit_review = submit_review.clone();
        move |_| submit_review("unreviewed", true)
    };
    let confirm_review = {
        let submit_review = submit_review.clone();
        move |_| submit_review("confirmed", true)
    };
    let reject_review = move |_| submit_review("rejected", false);

    view! {
        <aside class="audio-meta detection-review-card">
            <div class="detection-review-header">
                <h3>"Review"</h3>
                {move || {
                    detection.get().map(|d| {
                        let state = d.review_state.unwrap_or_else(|| "unreviewed".to_string());
                        let state_class = review_state_class(&state);
                        view! { <span class=state_class>{state}</span> }
                    })
                }}
            </div>
            <div class="detection-review-grid">
                <label>
                    <span>"Label"</span>
                    <input
                        id=label_input_id.clone()
                        list=datalist_id.clone()
                        type="text"
                        prop:value=move || label_value.get()
                        on:input=move |event| {
                            let value = event_target_value(&event);
                            label_value.set(value.clone());
                            if let Some(category) = suggested_category_for_label(
                                &suggestions.get_untracked(),
                                &value,
                            ) {
                                selected_known_label.set(value);
                                category_value.set(category);
                            } else {
                                selected_known_label.set(String::new());
                            }
                        }
                    />
                </label>
                <label>
                    <span>"Known label"</span>
                    <select
                        prop:value=move || selected_known_label.get()
                        on:change=move |event| {
                            let selected_label = event_target_value(&event);
                            selected_known_label.set(selected_label.clone());
                            label_value.set(selected_label.clone());
                            if let Some(category) = suggested_category_for_label(
                                &suggestions.get_untracked(),
                                &selected_label,
                            ) {
                                category_value.set(category);
                            }
                        }
                    >
                        <option value="">"Select a known label…"</option>
                        {move || suggestions.get().into_iter().map(|suggestion| {
                            let label = suggestion.name;
                            let category = suggestion.category.unwrap_or_else(|| "unknown".to_string());
                            let display = match suggestion.count {
                                Some(count) => format!("{label} — {category} · {count}"),
                                None => format!("{label} — {category}"),
                            };
                            view! { <option value=label>{display}</option> }
                        }).collect_view()}
                    </select>
                </label>
                <label>
                    <span>"Category"</span>
                    <input
                        id=category_input_id.clone()
                        type="text"
                        prop:value=move || category_value.get()
                        on:input=move |event| category_value.set(event_target_value(&event))
                    />
                </label>
                <datalist id=datalist_id>
                    {move || suggestions.get().into_iter().map(|suggestion| {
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
                        id=notes_input_id.clone()
                        prop:value=move || notes_value.get()
                        on:input=move |event| notes_value.set(event_target_value(&event))
                    ></textarea>
                </label>
                <label class="review-training-toggle">
                    <span>"Training dataset"</span>
                    <select
                        prop:value=move || training_example_kind.get()
                        on:change=move |event| training_example_kind.set(event_target_value(&event))
                    >
                        <option value="none">"Do not include"</option>
                        <option value="positive">"Positive example"</option>
                        <option value="negative">"Negative / background example"</option>
                    </select>
                </label>
            </div>
            <div class="detection-review-actions">
                <button
                    class="btn-sm"
                    disabled=move || pending.get()
                    on:click=save_unconfirmed_review
                >
                    "Save unconfirmed"
                </button>
                <button
                    class="btn-sm btn-primary"
                    disabled=move || pending.get()
                    on:click=confirm_review
                >
                    "Confirm"
                </button>
                <button
                    class="btn-sm btn-danger"
                    disabled=move || pending.get()
                    on:click=reject_review
                >
                    "Reject"
                </button>
            </div>
            {move || review_message.get().map(|message| view! {
                <span class="review-status-ok">{message}</span>
            })}
            {move || review_error.get().map(|message| view! {
                <span class="daily-error">{message}</span>
            })}
        </aside>
    }
}

#[cfg(test)]
mod tests {
    use super::training_kind_for_review;

    #[test]
    fn only_confirmed_reviews_can_create_training_examples() {
        assert_eq!(
            training_kind_for_review("confirmed", "positive"),
            Some("positive".to_string())
        );
        assert_eq!(
            training_kind_for_review("confirmed", "negative"),
            Some("negative".to_string())
        );
        assert_eq!(training_kind_for_review("unreviewed", "positive"), None);
        assert_eq!(training_kind_for_review("confirmed", "none"), None);
    }
}

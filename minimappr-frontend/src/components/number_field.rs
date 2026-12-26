//! The number input of every settings form.
//!
//! A text input, not `type="number"`: a browser reports "-" or "1e999" in a number
//! input as an empty text, which cannot be told from a cleared field.

use super::draft::NumberDraft;
use super::number_rules::NumberRules;
use leptos::prelude::*;

/// For forms that keep their texts themselves.
#[component]
pub fn NumberInput(
    #[prop(into)] label: String,
    rules: NumberRules,
    #[prop(into)] text: Signal<String>,
    on_text: Callback<String>,
    #[prop(into)] error: Signal<Option<String>>,
    /// The field was left with a changed text.
    #[prop(optional)]
    on_left: Option<Callback<()>>,
    #[prop(optional)] class: &'static str,
    #[prop(optional)] placeholder: &'static str,
) -> impl IntoView {
    view! {
        <span class="number-field">
            <input
                type="text"
                inputmode=if rules.is_never_negative() { "decimal" } else { "text" }
                autocomplete="off"
                class=class
                placeholder=placeholder
                aria-label=label
                aria-invalid=move || if error.with(Option::is_some) { "true" } else { "false" }
                prop:value=move || text.get()
                on:input=move |event| on_text.run(event_target_value(&event))
                on:change=move |_| if let Some(on_left) = on_left { on_left.run(()) }
            />
            {move || error.get().map(|problem| view! {
                <small class="number-field-error" role="alert">{problem}</small>
            })}
        </span>
    }
}

#[component]
pub fn NumberField(
    draft: NumberDraft,
    #[prop(optional)] class: &'static str,
    #[prop(optional)] placeholder: &'static str,
) -> impl IntoView {
    view! {
        <NumberInput
            label=draft.label
            rules=draft.rules
            text=Signal::derive(move || draft.text().get())
            on_text=Callback::new(move |text| draft.text().change(text))
            error=Signal::derive(move || draft.error())
            on_left=Callback::new(move |()| draft.show_errors())
            class=class
            placeholder=placeholder
        />
    }
}

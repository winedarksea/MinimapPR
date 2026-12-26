//! The number input of every settings form.
//!
//! A text input, not `type="number"`: a browser reports "-" or "1e999" in a number
//! input as an empty text, which cannot be told from a cleared field.

use super::draft::NumberDraft;
use super::number_rules::NumberRules;
use leptos::prelude::*;
use wasm_bindgen::JsCast;

/// Not a button: an error appearing between press and release would move "Save" away
/// from the pointer and lose the click. Safari gives no target for a pressed button.
fn moves_to_another_field(event: &web_sys::FocusEvent) -> bool {
    event
        .related_target()
        .and_then(|target| target.dyn_into::<web_sys::Element>().ok())
        .is_some_and(|element| matches!(element.tag_name().as_str(), "INPUT" | "SELECT" | "TEXTAREA"))
}

/// For forms that keep their texts themselves.
#[component]
pub fn NumberInput(
    #[prop(into)] label: String,
    rules: NumberRules,
    #[prop(into)] text: Signal<String>,
    on_text: Callback<String>,
    #[prop(into)] error: Signal<Option<String>>,
    /// The focus went from this field, after typing in it, to another one.
    #[prop(optional)]
    on_left: Option<Callback<()>>,
    #[prop(optional)] class: &'static str,
    #[prop(optional)] placeholder: &'static str,
) -> impl IntoView {
    let was_typed_in = StoredValue::new(false);
    let left_after_typing = move |event: web_sys::FocusEvent| {
        // None: the page was left, which takes the focus from the field after its state is gone.
        let was_typed_in = was_typed_in.try_get_value().unwrap_or(false);
        if let Some(on_left) = on_left.filter(|_| was_typed_in && moves_to_another_field(&event)) {
            on_left.run(());
        }
    };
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
                on:input=move |event| {
                    was_typed_in.set_value(true);
                    on_text.run(event_target_value(&event));
                }
                on:focusout=left_after_typing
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

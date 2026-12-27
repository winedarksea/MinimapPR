//! The building blocks of a selected item: name, facts, actions, technical details.

use leptos::prelude::*;

pub const NOT_RECORDED: &str = "Not recorded";

pub fn or_not_recorded(text: Option<String>) -> String {
    text.filter(|text| !text.is_empty()).unwrap_or_else(|| NOT_RECORDED.to_string())
}

/// "action_failed" → "Action failed".
pub fn words_of(wire_value: &str) -> String {
    let words = wire_value.replace('_', " ");
    let mut letters = words.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => NOT_RECORDED.to_string(),
    }
}

/// `children`: age, status and score, in one line that wraps.
#[component]
pub fn NameAndFacts(#[prop(into)] name: Signal<String>, children: Children) -> impl IntoView {
    view! {
        <h2 class="selected-item-name">{name}</h2>
        <div class="selected-item-facts">{children()}</div>
    }
}

/// The buttons under the place. Buttons for other pages go here too.
#[component]
pub fn ActionRow(children: Children) -> impl IntoView {
    view! { <div class="selected-item-actions">{children()}</div> }
}

/// Closed at first; the browser keeps it open while polls change the values.
#[component]
pub fn TechnicalDetails(#[prop(into)] rows: Signal<Vec<(&'static str, String)>>) -> impl IntoView {
    view! {
        <details class="selected-item-technical">
            <summary>"Technical details"</summary>
            <dl>
                {move || rows.get().into_iter().map(|(label, value)| view! {
                    <dt>{label}</dt>
                    <dd>{value}</dd>
                }).collect_view()}
            </dl>
        </details>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_values_read_as_words() {
        assert_eq!(words_of("action_failed"), "Action failed");
        assert_eq!(words_of(""), NOT_RECORDED);
    }
}

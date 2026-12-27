//! What the review form gets from a page that shows one call after another: Skip, a pause
//! after each change of call, and single keys for the decisions.

use leptos::ev;
use leptos::prelude::*;
use wasm_bindgen::JsCast;

#[derive(Clone, Copy)]
pub struct ReviewQueueHost {
    pub on_skip: Callback<()>,
    /// Leaves a call that has a decision.
    pub on_next: Callback<()>,
    /// False for a moment after another call was opened: the second click of a double click
    /// would otherwise decide a call nobody has seen.
    pub may_decide: Signal<bool>,
    /// The latest record of this call arrived; it may say that somebody decided it meanwhile.
    pub on_record_loaded: Callback<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecisionKey {
    Confirm,
    Correct,
    Reject,
    Skip,
}

impl DecisionKey {
    const ALL: [Self; 4] = [Self::Confirm, Self::Correct, Self::Reject, Self::Skip];

    pub(super) fn letter(self) -> &'static str {
        match self {
            Self::Confirm => "c",
            Self::Correct => "e",
            Self::Reject => "r",
            Self::Skip => "s",
        }
    }

    fn of_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|decision| decision.letter().eq_ignore_ascii_case(key))
    }
}

const INPUT_TYPES_WITHOUT_TEXT: [&str; 7] = ["checkbox", "radio", "button", "submit", "reset", "range", "file"];

/// Letters typed here are text, or pick an option.
pub fn takes_typed_letters(element: &web_sys::Element) -> bool {
    match element.tag_name().to_ascii_lowercase().as_str() {
        "textarea" | "select" => true,
        "input" => {
            let kind = element.get_attribute("type").unwrap_or_default().to_ascii_lowercase();
            !INPUT_TYPES_WITHOUT_TEXT.contains(&kind.as_str())
        }
        _ => element.dyn_ref::<web_sys::HtmlElement>().is_some_and(web_sys::HtmlElement::is_content_editable),
    }
}

/// Runs `decide` for a decision key pressed anywhere on the page, until the form goes.
pub(super) fn listen_for_decision_keys(decide: impl Fn(DecisionKey) + 'static) {
    let listener = window_event_listener(ev::keydown, move |event| {
        // A held key repeats, and would go on through the calls that follow.
        let is_plain_press = !(event.ctrl_key()
            || event.meta_key()
            || event.alt_key()
            || event.repeat()
            || event.is_composing()
            || event.default_prevented());
        let is_typing = event
            .target()
            .and_then(|target| target.dyn_into::<web_sys::Element>().ok())
            .is_some_and(|element| takes_typed_letters(&element));
        if !is_plain_press || is_typing {
            return;
        }
        if let Some(key) = DecisionKey::of_key(&event.key()) {
            // Correct moves the focus into the label; the letter must not land there.
            event.prevent_default();
            decide(key);
        }
    });
    on_cleanup(move || listener.remove());
}

/// The letter on its button. Hidden from the button's name; `aria-keyshortcuts` tells it.
#[component]
pub(super) fn DecisionKeyHint(is_shown: bool, key: DecisionKey) -> impl IntoView {
    is_shown.then(|| view! { <kbd class="decision-key" aria-hidden="true">{key.letter().to_uppercase()}</kbd> })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_decision_has_a_letter_of_its_own() {
        for key in DecisionKey::ALL {
            assert_eq!(DecisionKey::of_key(key.letter()), Some(key));
            assert_eq!(DecisionKey::of_key(&key.letter().to_uppercase()), Some(key));
        }
        assert_eq!(DecisionKey::of_key("Enter"), None);
        assert_eq!(DecisionKey::of_key(""), None);
    }
}

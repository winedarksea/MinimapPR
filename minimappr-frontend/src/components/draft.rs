//! What someone typed but has not saved, kept apart from the stored value.
//!
//! A form shows the typed value where there is one, else the stored one. Polls and
//! live events change only the stored value, so they never erase typing.

use super::number_rules::NumberRules;
use leptos::prelude::*;

pub struct Draft<T: Send + Sync + 'static> {
    stored: Signal<T>,
    typed: RwSignal<Option<T>>,
}

impl<T: Send + Sync + 'static> Clone for Draft<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Send + Sync + 'static> Copy for Draft<T> {}

impl<T: Clone + PartialEq + Send + Sync + 'static> Draft<T> {
    pub fn of(stored: impl Into<Signal<T>>) -> Self {
        Self { stored: stored.into(), typed: RwSignal::new(None) }
    }

    pub fn get(self) -> T {
        self.typed.get().unwrap_or_else(|| self.stored.get())
    }

    pub fn get_untracked(self) -> T {
        self.typed.get_untracked().unwrap_or_else(|| self.stored.get_untracked())
    }

    pub fn change(self, value: T) {
        self.typed.set(Some(value));
    }

    pub fn is_changed(self) -> bool {
        self.typed.with(Option::is_some)
    }

    pub fn is_changed_untracked(self) -> bool {
        self.typed.with_untracked(Option::is_some)
    }

    /// The server stored `saved`: show the stored value again, unless more was typed meanwhile.
    pub fn saved(self, saved: &T) {
        // `None` when the page was left during the save.
        if self.typed.try_with_untracked(|typed| typed.as_ref() == Some(saved)) == Some(true) {
            self.typed.set(None);
        }
    }
}

/// A number being typed. Errors appear once another field is entered or a save was
/// tried, not while a "-" is on its way to "-0.5".
#[derive(Clone, Copy)]
pub struct NumberDraft {
    pub label: &'static str,
    pub rules: NumberRules,
    text: Draft<String>,
    is_checked: RwSignal<bool>,
}

impl NumberDraft {
    pub fn of(label: &'static str, rules: NumberRules, stored: impl Into<Signal<String>>) -> Self {
        Self { label, rules, text: Draft::of(stored), is_checked: RwSignal::new(false) }
    }

    /// For a form that starts empty or with a suggestion.
    pub fn starting_with(label: &'static str, rules: NumberRules, text: &str) -> Self {
        Self::of(label, rules, Signal::stored(text.to_string()))
    }

    pub fn text(self) -> Draft<String> {
        self.text
    }

    pub fn is_changed(self) -> bool {
        self.text.is_changed()
    }

    pub fn show_errors(self) {
        self.is_checked.set(true);
    }

    pub fn error(self) -> Option<String> {
        self.is_checked.get().then(|| self.rules.parse(&self.text.get()).err()).flatten()
    }

    /// The value to send, or a sentence that names the field. Marks the field when it is wrong.
    pub fn value_to_send(self) -> Result<Option<f64>, String> {
        self.show_errors();
        self.rules
            .parse(&self.text.get_untracked())
            .map_err(|problem| format!("{}: {problem}", self.label))
    }
}

/// All values of a form, or every problem in one sentence.
pub fn values_to_send<const COUNT: usize>(drafts: [NumberDraft; COUNT]) -> Result<[Option<f64>; COUNT], String> {
    let outcomes = drafts.map(NumberDraft::value_to_send);
    let problems: Vec<String> = outcomes.iter().filter_map(|outcome| outcome.clone().err()).collect();
    if problems.is_empty() {
        Ok(outcomes.map(|outcome| outcome.unwrap_or_default()))
    } else {
        Err(not_saved(&problems))
    }
}

pub fn not_saved(problems: &[String]) -> String {
    format!("Not saved. {}", problems.join("; "))
}

/// A stored number as text; an absent one is blank, never 0.
pub fn number_text(stored: Option<f64>) -> String {
    stored.map(|number| number.to_string()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_outlives_a_new_stored_value_until_it_is_saved() {
        Owner::new().with(|| {
            let stored = RwSignal::new("1".to_string());
            let draft = Draft::of(stored);
            stored.set("2".to_string());
            assert_eq!(draft.get_untracked(), "2", "an untouched field follows the server");
            draft.change("7".to_string());
            stored.set("3".to_string());
            assert_eq!(draft.get_untracked(), "7");
            draft.saved(&"6".to_string());
            assert_eq!(draft.get_untracked(), "7", "typed on while 6 was being saved");
            draft.saved(&"7".to_string());
            assert_eq!(draft.get_untracked(), "3");
            assert!(!draft.is_changed_untracked());
        });
    }

    #[test]
    fn a_form_sends_all_values_or_names_every_problem() {
        Owner::new().with(|| {
            let latitude = NumberDraft::starting_with("Latitude", NumberRules::required(), "41.80");
            let port = NumberDraft::starting_with("Port", NumberRules::optional(), "");
            assert_eq!(values_to_send([latitude, port]), Ok([Some(41.8), None]));
            latitude.text().change(String::new());
            port.text().change("-".to_string());
            let problem = values_to_send([latitude, port]).unwrap_err();
            assert_eq!(problem, "Not saved. Latitude: enter a number; Port: is not a number");
        });
    }

    #[test]
    fn an_absent_number_is_blank() {
        assert_eq!(number_text(None), "");
        assert_eq!(number_text(Some(0.0)), "0");
    }
}

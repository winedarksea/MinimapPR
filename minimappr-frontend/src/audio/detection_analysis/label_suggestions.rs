//! Known labels offered by the review form, with their categories.

use crate::api::http_failure_text;
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct LabelSuggestion {
    #[serde(default)]
    pub(super) name: String,
    #[serde(default)]
    pub(super) category: Option<String>,
    #[serde(default)]
    pub(super) count: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct LabelSuggestionResponse {
    #[serde(default)]
    labels: Vec<LabelSuggestion>,
}

pub(super) fn suggested_category_for_label(suggestions: &[LabelSuggestion], label: &str) -> Option<String> {
    suggestions
        .iter()
        .find(|suggestion| suggestion.name == label)
        .and_then(|suggestion| suggestion.category.clone())
}

/// The offered labels, and why there are none when their load failed.
#[derive(Clone, Copy)]
pub(super) struct LabelSuggestionSignals {
    pub(super) suggestions: RwSignal<Vec<LabelSuggestion>>,
    pub(super) load_error: RwSignal<Option<String>>,
}

impl LabelSuggestionSignals {
    pub(super) fn new() -> Self {
        Self { suggestions: RwSignal::new(Vec::new()), load_error: RwSignal::new(None) }
    }

    pub(super) fn load(self) {
        spawn_local(async move {
            // The form may be gone when the answer arrives.
            match fetch_label_suggestions().await {
                Ok(labels) => {
                    self.suggestions.try_set(labels);
                    self.load_error.try_set(None);
                }
                Err(reason) => {
                    self.load_error.try_set(Some(reason));
                }
            }
        });
    }
}

async fn fetch_label_suggestions() -> Result<Vec<LabelSuggestion>, String> {
    let response = Request::get("/api/v1/labels").send().await.map_err(|error| error.to_string())?;
    if !response.ok() {
        return Err(http_failure_text(response).await);
    }
    let answer = response.json::<LabelSuggestionResponse>().await.map_err(|error| error.to_string())?;
    Ok(answer.labels)
}

#[cfg(test)]
mod tests {
    use super::{suggested_category_for_label, LabelSuggestion};

    #[test]
    fn suggestion_selection_autofills_category_without_restricting_free_text() {
        let suggestions = vec![LabelSuggestion {
            name: "ambient".to_string(),
            category: Some("background".to_string()),
            count: None,
        }];

        assert_eq!(
            suggested_category_for_label(&suggestions, "ambient"),
            Some("background".to_string())
        );
        assert_eq!(
            suggested_category_for_label(&suggestions, "custom label"),
            None
        );
    }
}

//! Known labels offered by the review form, with their categories.

use gloo_net::http::Request;
use leptos::prelude::*;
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

pub(super) async fn load_label_suggestions_into(suggestions: RwSignal<Vec<LabelSuggestion>>) {
    match Request::get("/api/v1/labels").send().await {
        Ok(resp) if resp.ok() => match resp.json::<LabelSuggestionResponse>().await {
            Ok(payload) => suggestions.set(payload.labels),
            Err(error) => log::warn!("label suggestions parse failed: {error}"),
        },
        Ok(resp) => log::warn!("label suggestions HTTP {}", resp.status()),
        Err(error) => log::warn!("label suggestions fetch failed: {error}"),
    }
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

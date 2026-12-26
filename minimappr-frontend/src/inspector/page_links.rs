//! Links from the selected item to the pages about its call and its label.

use crate::analysis_filters::{AnalysisFilterValues, RollingWindow};
use crate::api::ReviewQueueToggles;
use crate::browser_time_zone::browser_time_zone;
use crate::components::encoded_link::EncodedLink;
use crate::pages::review::review_address;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;

fn trends_address(label: &str, time_zone: String) -> String {
    let filters = AnalysisFilterValues {
        time_zone: Some(time_zone),
        ..AnalysisFilterValues::with_default_window(RollingWindow::ThirtyDays)
    };
    format!("/analysis/labels/{}?{}", encode_uri_component_pure(label), filters.to_query_string())
}

/// Opens the call on the Review page.
#[component]
pub fn ReviewLink(call_id: String) -> impl IntoView {
    view! {
        <EncodedLink class="btn-sm" href=review_address(Some(&call_id), ReviewQueueToggles::default())>
            "Review"
        </EncodedLink>
    }
}

/// Opens the history of the label; nothing for an item without one, or for a person's voice.
#[component]
pub fn TrendsLink(
    #[prop(into)] label: Signal<Option<String>>,
    #[prop(into)] is_voice: Signal<bool>,
) -> impl IntoView {
    // Polls renew the record; the link must keep the focus.
    let label = Memo::new(move |_| label.get().filter(|label| !label.is_empty() && !is_voice.get()));
    move || {
        label.get().map(|label| view! {
            <EncodedLink class="btn-sm" href=trends_address(&label, browser_time_zone())>"View trends"</EncodedLink>
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_with_reserved_characters_stays_one_path_segment() {
        assert_eq!(
            trends_address("Owl/50% #2?", "America/Chicago".to_string()),
            "/analysis/labels/Owl%2F50%25%20%232%3F?window=30d&tz=America%2FChicago&basis=corrected"
        );
    }
}

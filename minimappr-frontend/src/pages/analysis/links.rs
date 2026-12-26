//! Links between the Analysis pages. Each carries the filters shown.

use crate::analysis_filters::{AnalysisFilterValues, TimeSpan};
use crate::pages::analysis::filter_address::{AnalysisFilters, CALLS_PATH, HEATMAP_PATH, LABEL_HISTORY_PATH};
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;

/// The history of a label over the period of `values`. The label is in the path, so not in the query.
pub fn label_history_address(values: &AnalysisFilterValues, label: &str) -> String {
    let values = AnalysisFilterValues { label: None, ..values.clone() };
    format!("{LABEL_HISTORY_PATH}{}?{}", encode_uri_component_pure(label), values.to_query_string())
}

pub fn label_heatmap_address(values: &AnalysisFilterValues, label: &str) -> String {
    let values = AnalysisFilterValues { label: Some(label.to_string()), ..values.clone() };
    format!("{HEATMAP_PATH}?{}", values.to_query_string())
}

/// The calls behind a count. `time_span`: the part of the period that was counted, `None` for all of it.
pub fn calls_address(values: &AnalysisFilterValues, label: &str, time_span: Option<TimeSpan>) -> String {
    let values = AnalysisFilterValues { label: Some(label.to_string()), time_span, ..values.clone() };
    format!("{CALLS_PATH}?{}", values.to_query_string())
}

/// Opened by us, not by the router's own click handler: see `AnalysisFilters::open`.
#[component]
pub fn AddressLink(
    filters: AnalysisFilters,
    #[prop(into)] address: Signal<String>,
    children: Children,
) -> impl IntoView {
    let on_click = move |event: web_sys::MouseEvent| {
        let is_plain_click = event.button() == 0
            && !(event.ctrl_key() || event.meta_key() || event.shift_key() || event.alt_key());
        if is_plain_click {
            event.prevent_default();
            filters.follow_link(&address.get_untracked());
        }
    };
    view! {
        // Runs before the router's listener, which is on the window and leaves a handled click alone.
        <a href=move || address.get() on:click=on_click>{children()}</a>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis_filters::{CountBasis, RollingWindow};

    #[test]
    fn links_keep_the_filters_and_the_exact_period() {
        let mut values = AnalysisFilterValues::with_default_window(RollingWindow::SevenDays);
        values.classifier = Some("birdnet".to_string());
        values.basis = CountBasis::Model;
        values.time_zone = Some("Asia/Kolkata".to_string());
        values.label = Some("Blue Jay".to_string());
        let span = TimeSpan { start: "a+1".to_string(), end: "b".to_string() };
        values.time_span = Some(span.clone());
        let kept = "window=7d&classifier=birdnet&tz=Asia%2FKolkata&basis=model";
        let exactly = "start=a%2B1&end=b";
        assert_eq!(label_history_address(&values, "AC/DC"), format!("/analysis/labels/AC%2FDC?{kept}&{exactly}"));
        assert_eq!(label_heatmap_address(&values, "AC/DC"), format!("/analysis/heatmap?{kept}&label=AC%2FDC&{exactly}"));
        assert_eq!(calls_address(&values, "AC/DC", None), format!("/analysis/calls?{kept}&label=AC%2FDC"));
        assert_eq!(
            calls_address(&values, "AC/DC", Some(span)),
            format!("/analysis/calls?{kept}&label=AC%2FDC&{exactly}")
        );
    }
}

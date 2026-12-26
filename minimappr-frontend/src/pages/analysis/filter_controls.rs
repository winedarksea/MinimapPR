//! The period buttons and the line that states the filters, shared by the Analysis pages.

use crate::analysis_filters::{AnalysisPeriod, RollingWindow};
use crate::pages::analysis::filter_address::{filter_summary_text, AnalysisFilters};
use crate::pages::analysis::period::period_text;
use leptos::prelude::*;

/// The periods of the label and call pages.
pub const LABEL_WINDOWS: &[RollingWindow] =
    &[RollingWindow::OneDay, RollingWindow::SevenDays, RollingWindow::ThirtyDays, RollingWindow::OneYear];

/// Change the period in the address. None is pressed while a day or a part of one is shown.
#[component]
pub fn WindowButtons(filters: AnalysisFilters, windows: &'static [RollingWindow]) -> impl IntoView {
    let shown = Memo::new(move |_| {
        let values = filters.values();
        match values.period {
            AnalysisPeriod::Rolling(window) if values.time_span.is_none() => Some(window),
            _ => None,
        }
    });
    windows
        .iter()
        .copied()
        .map(|window| view! {
            <button
                type="button"
                class="btn-sm"
                class:active=move || shown.get() == Some(window)
                aria-pressed=move || (shown.get() == Some(window)).to_string()
                on:click=move |_| filters.change(|values| {
                    values.period = AnalysisPeriod::Rolling(window);
                    values.time_span = None;
                })
            >{window.as_parameter()}</button>
        })
        .collect_view()
}

/// "American Robin · Last 7 days · all classifiers · corrected names · time zone America/Chicago";
/// the label only on pages whose address narrows them to one.
#[component]
pub fn FilterSummary(filters: AnalysisFilters, #[prop(optional)] names_label: bool) -> impl IntoView {
    view! {
        <span class="analysis-filter-summary">
            {move || {
                let values = filters.values();
                let summary = filter_summary_text(&period_text(&values), &values);
                match values.label.filter(|_| names_label) {
                    Some(label) => format!("{label} · {summary}"),
                    None => summary,
                }
            }}
        </span>
    }
}

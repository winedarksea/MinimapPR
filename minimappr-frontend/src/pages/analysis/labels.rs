//! Every label heard in the chosen period, with its count and share of all calls.

use crate::event_text::{age_text, percent_text};
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::count_basis::call_total_text;
use crate::pages::analysis::daily_matrix::call_count_text;
use crate::pages::analysis::filter_address::{shared_request_parameters, AnalysisFilters, AnalysisPage};
use crate::pages::analysis::filter_controls::{FilterSummary, WindowButtons, LABEL_WINDOWS};
use crate::pages::analysis::links::{calls_address, label_heatmap_address, label_history_address, AddressLink};
use crate::pages::analysis::loading_notice::LoadingNotice;
use crate::pages::analysis::period::period_request_parameters;
use leptos::prelude::*;
use serde::Deserialize;

pub use crate::pages::analysis::label_history::LabelDetailView;

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct LabelSummary {
    label: String,
    count: u32,
    last_seen_ns: Option<i64>,
    node_count: Option<u32>,
    category: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct LabelsResponse {
    /// The calls of all labels.
    total: u32,
    label_count: u32,
    labels: Vec<LabelSummary>,
}

#[component]
pub fn LabelSummaryView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let request_address = Memo::new(move |_| {
        filters.is_open(AnalysisPage::Labels).then(|| {
            let values = filters.values();
            let period = period_request_parameters(&values);
            format!("/api/v1/analytics/labels?{period}{}", shared_request_parameters(&values))
        })
    });
    let answer = load_analysis_answer::<LabelsResponse>(request_address);

    view! {
        <div class="labels-view">
            <div class="daily-toolbar">
                <WindowButtons filters windows=LABEL_WINDOWS />
                <FilterSummary filters />
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>

            {move || match answer.get() {
                AnalysisAnswer::Loading => view! { <div class="empty-state"><LoadingNotice /></div> }.into_any(),
                AnalysisAnswer::Failed(_) => ().into_any(),
                AnalysisAnswer::Loaded(answer) if answer.labels.is_empty() => {
                    view! { <div class="empty-state">"No detections in this period"</div> }.into_any()
                }
                AnalysisAnswer::Loaded(answer) => view! { <LabelTable filters answer /> }.into_any(),
            }}
        </div>
    }
}

#[component]
fn LabelTable(filters: AnalysisFilters, answer: LabelsResponse) -> impl IntoView {
    let total = answer.total;
    let table = NodeRef::<leptos::html::Table>::new();
    filters.focus_followed_link_when_shown(table);
    view! {
        <p class="analysis-count-summary">{call_total_text(total, answer.label_count, answer.labels.len())}</p>
        <table class="data-table labels-table" node_ref=table>
            <thead>
                <tr>
                    <th>"Label"</th>
                    <th>"Category"</th>
                    <th class="label-count">"Count"</th>
                    <th title="Of all calls with these filters">"Share"</th>
                    <th>"Nodes"</th>
                    <th>"Last seen"</th>
                    <th></th>
                </tr>
            </thead>
            <tbody>
                {answer.labels.into_iter().map(|row| view! { <LabelRow filters row total /> }).collect_view()}
            </tbody>
        </table>
    }
}

#[component]
fn LabelRow(filters: AnalysisFilters, row: LabelSummary, total: u32) -> impl IntoView {
    let share = f64::from(row.count) / f64::from(total.max(1));
    let label_text = row.label.clone();
    let label = StoredValue::new(row.label.clone());
    let history_address = Memo::new(move |_| label.with_value(|label| label_history_address(&filters.values(), label)));
    let heatmap_address = Memo::new(move |_| label.with_value(|label| label_heatmap_address(&filters.values(), label)));
    let all_calls_address = Memo::new(move |_| {
        let values = filters.values();
        label.with_value(|label| calls_address(&values, label, values.time_span.clone()))
    });
    view! {
        <tr>
            <td><AddressLink filters address=history_address><strong>{label_text}</strong></AddressLink></td>
            <td>{row.category.unwrap_or_else(|| "—".into())}</td>
            <td class="mono label-count">
                <AddressLink
                    filters
                    address=all_calls_address
                    attr:aria-label=format!("{}, {}", row.label, call_count_text(row.count))
                >{row.count}</AddressLink>
            </td>
            <td>
                <span class="label-share">
                    <span class="label-share-track">
                        <span class="tqi-bar" style:width=format!("{:.1}%", share * 100.0)></span>
                    </span>
                    <span class="mono label-share-text">{percent_text(share)}</span>
                </span>
            </td>
            <td class="mono">{row.node_count.unwrap_or(0)}</td>
            <td class="mono">{age_text(row.last_seen_ns, js_sys::Date::now())}</td>
            <td class="label-links">
                <AddressLink filters address=history_address><span class="btn-sm">"Detail →"</span></AddressLink>
                <AddressLink filters address=heatmap_address attr:aria-label=format!("Heatmap of {}", row.label)>
                    <span class="btn-sm">"Map →"</span>
                </AddressLink>
            </td>
        </tr>
    }
}

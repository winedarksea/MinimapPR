//! One label over the chosen period: totals, histograms and its newest calls.

use crate::event_text::age_text;
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::call_table::CallTable;
use crate::pages::analysis::filter_address::{shared_request_parameters, AnalysisFilters};
use crate::pages::analysis::filter_controls::{FilterSummary, WindowButtons, LABEL_WINDOWS};
use crate::pages::analysis::links::{calls_address, label_heatmap_address, AddressLink};
use crate::pages::analysis::loading_notice::LoadingNotice;
use crate::pages::analysis::period::period_request_parameters;
use crate::state::Detection;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;
use leptos_router::components::A;
use serde::Deserialize;

const RECENT_CALLS_SHOWN: u32 = 50;
/// 24 names do not fit below 24 bars where three histograms stand side by side.
const HOURS_PER_NAMED_BAR: usize = 3;
const HISTOGRAM_BAR_HEIGHT_PX: f64 = 48.0;
const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct LabelDetailResponse {
    label: String,
    total: u32,
    first_seen_ns: Option<i64>,
    last_seen_ns: Option<i64>,
    hour_histogram: Vec<u32>,
    dow_histogram: Vec<u32>,
    month_histogram: Vec<u32>,
    recent: Vec<Detection>,
}

#[component]
pub fn LabelDetailView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let label = Memo::new(move |_| filters.label_of_history());
    let request_address = Memo::new(move |_| {
        label.get().map(|label| {
            let values = filters.values();
            format!(
                "/api/v1/analytics/labels/{}?{}{}&recent_limit={RECENT_CALLS_SHOWN}",
                encode_uri_component_pure(&label),
                period_request_parameters(&values),
                shared_request_parameters(&values)
            )
        })
    });
    let answer = load_analysis_answer::<LabelDetailResponse>(request_address);
    let heatmap_address = Signal::derive(move || {
        label.get().map(|label| label_heatmap_address(&filters.values(), &label)).unwrap_or_default()
    });
    let heading = NodeRef::<leptos::html::H2>::new();
    filters.focus_heading_when_shown(heading);
    let toolbar = NodeRef::<leptos::html::Div>::new();
    filters.focus_followed_link_when_shown(toolbar);

    view! {
        <div class="labels-view">
            <div class="daily-toolbar" node_ref=toolbar>
                <A href=move || filters.address_with_filters("/analysis/labels")>
                    <span class="btn-sm">"← All labels"</span>
                </A>
                <h2 class="daily-window-label label-detail-name" tabindex="-1" node_ref=heading>
                    {move || label.get().unwrap_or_else(|| "The address names no label".into())}
                </h2>
                <Show when=move || label.with(Option::is_some)>
                    <AddressLink
                        filters
                        address=heatmap_address
                        attr:aria-label=move || format!("Heatmap of {}", label.get().unwrap_or_default())
                    ><span class="btn-sm">"Map →"</span></AddressLink>
                </Show>
                <WindowButtons filters windows=LABEL_WINDOWS />
                <FilterSummary filters />
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>
            {move || match answer.get() {
                _ if label.get().is_none() => ().into_any(),
                AnalysisAnswer::Loading => view! { <div class="empty-state"><LoadingNotice /></div> }.into_any(),
                AnalysisAnswer::Failed(_) => ().into_any(),
                AnalysisAnswer::Loaded(detail) if detail.total == 0 => {
                    view! { <div class="empty-state">"No detections of this label with these filters"</div> }.into_any()
                }
                AnalysisAnswer::Loaded(detail) => view! { <LabelDetailBody filters data=detail /> }.into_any(),
            }}
        </div>
    }
}

#[component]
fn LabelDetailBody(filters: AnalysisFilters, data: LabelDetailResponse) -> impl IntoView {
    let now_ms = js_sys::Date::now();
    let total = data.total;
    let recent_title = match data.recent.len() {
        listed if listed < total as usize => format!("The newest {listed} of {total} calls"),
        _ => format!("Calls ({total})"),
    };
    let all_calls_address = {
        let label = data.label.clone();
        Signal::derive(move || {
            let values = filters.values();
            calls_address(&values, &label, values.time_span.clone())
        })
    };

    let body = NodeRef::<leptos::html::Div>::new();
    filters.focus_followed_link_when_shown(body);

    view! {
        <div class="label-detail-grid" node_ref=body>
            <div class="card">
                <div class="panel-header">"Overview"</div>
                <div class="label-detail-overview">
                    <div class="node-detail-label">"Total"</div>
                    <div class="mono label-detail-total">
                        <AddressLink filters address=all_calls_address attr:title="List these calls">{total}</AddressLink>
                    </div>
                    <div class="node-detail-label">"First seen"</div>
                    <div class="mono">{age_text(data.first_seen_ns, now_ms)}</div>
                    <div class="node-detail-label">"Last seen"</div>
                    <div class="mono">{age_text(data.last_seen_ns, now_ms)}</div>
                </div>
            </div>
            <Histogram title="Hour of day" counts=data.hour_histogram named_every=HOURS_PER_NAMED_BAR name_of=|hour| format!("{hour:02}") />
            <Histogram title="Day of week" counts=data.dow_histogram name_of=|day| WEEKDAYS[day % 7].to_string() />
            <Histogram title="Month of year" counts=data.month_histogram name_of=|month| MONTHS[month % 12].to_string() />
            <div class="card" style="grid-column:1 / -1">
                <div class="panel-header">{recent_title}</div>
                <CallTable filters calls=data.recent />
            </div>
        </div>
    }
}

#[component]
fn Histogram(
    title: &'static str,
    counts: Vec<u32>,
    name_of: fn(usize) -> String,
    /// 1 = every bar has its name below it; the others only when pointed at.
    #[prop(default = 1)]
    named_every: usize,
) -> impl IntoView {
    let highest = counts.iter().copied().max().unwrap_or(0).max(1);
    view! {
        <div class="card">
            <div class="panel-header">{title}</div>
            <div class="hist-row">
                {counts.into_iter().enumerate().map(|(index, count)| {
                    let share = f64::from(count) / f64::from(highest);
                    let height = (share * HISTOGRAM_BAR_HEIGHT_PX).max(if count > 0 { 2.0 } else { 0.0 });
                    let name = name_of(index);
                    let title = format!("{name}: {count}");
                    let has_visible_name = index % named_every == 0;
                    view! {
                        <div class="hist-slot" title=title>
                            <div class="hist-bar" style:height=format!("{height:.0}px")></div>
                            <span class="hist-tick" class:unnamed=!has_visible_name>{name}</span>
                        </div>
                    }
                }).collect_view()}
            </div>
        </div>
    }
}

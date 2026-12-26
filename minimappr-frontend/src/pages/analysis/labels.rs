use crate::analysis_filters::RollingWindow;
use crate::audio::detection_actions::{audio_analysis_href, DetectionAudioActions};
use crate::event_text::{age_text, id_score_text};
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::count_basis::call_total_text;
use crate::pages::analysis::filter_address::{
    filter_summary_text, shared_request_parameters, AnalysisFilters, AnalysisPage, WindowButton,
};
use crate::state::AppState;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;
use leptos_router::components::A;
use serde::Deserialize;

const LABEL_WINDOWS: [RollingWindow; 4] =
    [RollingWindow::OneDay, RollingWindow::SevenDays, RollingWindow::ThirtyDays, RollingWindow::OneYear];
const RECENT_CALLS_SHOWN: u32 = 50;

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct LabelSummary {
    label: String,
    count: u32,
    first_seen_ns: Option<i64>,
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

#[derive(Clone, Debug, Deserialize, PartialEq, Default)]
struct LabelDetailResponse {
    label: String,
    #[serde(default)]
    total: u32,
    first_seen_ns: Option<i64>,
    last_seen_ns: Option<i64>,
    #[serde(default)]
    hour_histogram: Vec<u32>,
    #[serde(default)]
    dow_histogram: Vec<u32>,
    #[serde(default)]
    month_histogram: Vec<u32>,
    #[serde(default)]
    recent: Vec<crate::state::Detection>,
}

#[component]
pub fn LabelSummaryView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let request_address = Memo::new(move |_| {
        filters.is_open(AnalysisPage::Labels).then(|| label_request_address(filters, "/api/v1/analytics/labels"))
    });
    let answer = load_analysis_answer::<LabelsResponse>(request_address);

    view! {
        <div class="labels-view">
            <div class="daily-toolbar">
                <WindowButtons filters />
                <FilterSummary filters />
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>

            {move || {
                let d = match answer.get() {
                    AnalysisAnswer::Loaded(labels) => labels,
                    AnalysisAnswer::Loading => return view! { <div class="empty-state">"Loading…"</div> }.into_any(),
                    AnalysisAnswer::Failed(_) => return ().into_any(),
                };
                if d.labels.is_empty() {
                    return view! { <div class="empty-state">"No detections in window"</div> }.into_any();
                }
                let totals = call_total_text(d.total, d.label_count, d.labels.len());
                let max_count = d.labels.iter().map(|l| l.count).max().unwrap_or(1).max(1);
                view! {
                    <p class="analysis-count-summary">{totals}</p>
                    <table class="data-table labels-table">
                        <thead>
                            <tr>
                                <th>"Label"</th>
                                <th>"Category"</th>
                                <th style="text-align:right">"Count"</th>
                                <th style="width:160px">"Share"</th>
                                <th>"Nodes"</th>
                                <th>"Last seen"</th>
                                <th></th>
                            </tr>
                        </thead>
                        <tbody>
                            {d.labels.into_iter().map(|row| {
                                let frac = (row.count as f64) / (max_count as f64);
                                let width = format!("{}%", (frac * 100.0).round() as u32);
                                let last_age = age_text(row.last_seen_ns, js_sys::Date::now());
                                let label = row.label.clone();
                                view! {
                                    <tr>
                                        <td><strong>{row.label.clone()}</strong></td>
                                        <td>{row.category.clone().unwrap_or_else(|| "—".into())}</td>
                                        <td class="mono" style="text-align:right">{row.count}</td>
                                        <td>
                                            <span class="tqi-bar" style:width=width></span>
                                        </td>
                                        <td class="mono">{row.node_count.unwrap_or(0)}</td>
                                        <td class="mono">{last_age}</td>
                                        <td>
                                            <LabelHistoryLink filters label />
                                        </td>
                                    </tr>
                                }
                            }).collect_view()}
                        </tbody>
                    </table>
                }.into_any()
            }}
        </div>
    }
}

#[component]
pub fn LabelDetailView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let label = Memo::new(move |_| filters.label_of_history());
    let request_address = Memo::new(move |_| {
        label.get().map(|label| {
            let path = format!("/api/v1/analytics/labels/{}", encode_uri_component_pure(&label));
            format!("{}&recent_limit={RECENT_CALLS_SHOWN}", label_request_address(filters, &path))
        })
    });
    let answer = load_analysis_answer::<LabelDetailResponse>(request_address);

    view! {
        <div class="labels-view">
            <div class="daily-toolbar">
                <A href=move || filters.address_with_filters("/analysis/labels")>
                    <span class="btn-sm">"← All labels"</span>
                </A>
                <span class="daily-window-label label-detail-name">
                    {move || label.get().unwrap_or_else(|| "The address names no label".into())}
                </span>
                <WindowButtons filters />
                <FilterSummary filters />
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>
            {move || match answer.get() {
                _ if label.get().is_none() => ().into_any(),
                AnalysisAnswer::Loading => view! { <div class="empty-state">"Loading…"</div> }.into_any(),
                AnalysisAnswer::Failed(_) => ().into_any(),
                AnalysisAnswer::Loaded(detail) if detail.total == 0 => {
                    view! { <div class="empty-state">"No detections of this label with these filters"</div> }.into_any()
                }
                AnalysisAnswer::Loaded(detail) => view! { <LabelDetailBody data=detail /> }.into_any(),
            }}
        </div>
    }
}

/// Opened by us, not by the router's own click handler: see `AnalysisFilters::open`.
#[component]
fn LabelHistoryLink(filters: AnalysisFilters, label: String) -> impl IntoView {
    let address = Memo::new(move |_| filters.label_history_address(&label));
    let on_click = move |event: web_sys::MouseEvent| {
        let is_plain_click = event.button() == 0
            && !(event.ctrl_key() || event.meta_key() || event.shift_key() || event.alt_key());
        if is_plain_click {
            event.prevent_default();
            filters.open(&address.get_untracked(), true);
        }
    };
    view! {
        // Runs before the router's listener, which is on the window and leaves a handled click alone.
        <a href=move || address.get() on:click=on_click>
            <span class="btn-sm">"Detail →"</span>
        </a>
    }
}

/// `path` with the period, zone and classifier the page shows.
fn label_request_address(filters: AnalysisFilters, path: &str) -> String {
    let window = filters.rolling_window().as_parameter();
    format!("{path}?window={window}{}", shared_request_parameters(&filters.values()))
}

#[component]
fn WindowButtons(filters: AnalysisFilters) -> impl IntoView {
    LABEL_WINDOWS.map(|window| view! { <WindowButton filters window /> }).collect_view()
}

#[component]
fn FilterSummary(filters: AnalysisFilters) -> impl IntoView {
    view! {
        <span class="analysis-filter-summary">
            {move || filter_summary_text(filters.rolling_window().as_text(), &filters.values())}
        </span>
    }
}

#[component]
fn LabelDetailBody(data: LabelDetailResponse) -> impl IntoView {
    let now_ms = js_sys::Date::now();
    let last_seen = age_text(data.last_seen_ns, now_ms);
    let first_seen = age_text(data.first_seen_ns, now_ms);
    let hour_max = *data.hour_histogram.iter().max().unwrap_or(&1).max(&1);
    let dow_max = *data.dow_histogram.iter().max().unwrap_or(&1).max(&1);
    let month_max = *data.month_histogram.iter().max().unwrap_or(&1).max(&1);
    let dow_names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    let month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];

    view! {
        <div class="label-detail-grid">
            <div class="card">
                <div class="panel-header">"Overview"</div>
                <div style="padding:12px;display:grid;grid-template-columns:auto 1fr;gap:4px 12px">
                    <div class="node-detail-label">"Total"</div>
                    <div class="mono label-detail-total">{data.total}</div>
                    <div class="node-detail-label">"First seen"</div>
                    <div class="mono">{first_seen}</div>
                    <div class="node-detail-label">"Last seen"</div>
                    <div class="mono">{last_seen}</div>
                </div>
            </div>
            <div class="card">
                <div class="panel-header">"Hour of day"</div>
                <div class="hist-row">
                    {data.hour_histogram.iter().enumerate().map(|(i, &c)| {
                        let frac = (c as f64) / (hour_max as f64);
                        let h = (frac * 48.0).max(if c > 0 { 2.0 } else { 0.0 });
                        let title = format!("{:02}:00 — {} detections", i, c);
                        view! {
                            <div class="hist-slot" title=title>
                                <div class="hist-bar" style:height=format!("{:.0}px", h)></div>
                                <span class="hist-tick">{format!("{:02}", i)}</span>
                            </div>
                        }
                    }).collect_view()}
                </div>
            </div>
            <div class="card">
                <div class="panel-header">"Day of week"</div>
                <div class="hist-row">
                    {data.dow_histogram.iter().enumerate().map(|(i, &c)| {
                        let frac = (c as f64) / (dow_max as f64);
                        let h = (frac * 48.0).max(if c > 0 { 2.0 } else { 0.0 });
                        let name = dow_names[i % 7];
                        view! {
                            <div class="hist-slot" title=format!("{name}: {c}")>
                                <div class="hist-bar" style:height=format!("{:.0}px", h)></div>
                                <span class="hist-tick">{name}</span>
                            </div>
                        }
                    }).collect_view()}
                </div>
            </div>
            <div class="card">
                <div class="panel-header">"Month of year"</div>
                <div class="hist-row">
                    {data.month_histogram.iter().enumerate().map(|(i, &c)| {
                        let frac = (c as f64) / (month_max as f64);
                        let h = (frac * 48.0).max(if c > 0 { 2.0 } else { 0.0 });
                        let name = month_names[i % 12];
                        view! {
                            <div class="hist-slot" title=format!("{name}: {c}")>
                                <div class="hist-bar" style:height=format!("{:.0}px", h)></div>
                                <span class="hist-tick">{name}</span>
                            </div>
                        }
                    }).collect_view()}
                </div>
            </div>
            <div class="card" style="grid-column:1 / -1">
                <div class="panel-header">{format!("Recent detections ({})", data.recent.len())}</div>
                <RecentDetList detections=data.recent />
            </div>
        </div>
    }
}

#[component]
fn RecentDetList(detections: Vec<crate::state::Detection>) -> impl IntoView {
    view! {
        <table class="data-table label-recent-table">
            <thead>
                <tr>
                    <th>"Heard"</th>
                    <th>"Node"</th>
                    <th>"ID score"</th>
                    <th>"Audio"</th>
                </tr>
            </thead>
            <tbody>
                {detections.into_iter().map(|d| {
                    let age = age_text(d.sound_time_ns, js_sys::Date::now());
                    let node = d.node_id.clone().unwrap_or_else(|| "—".into());
                    let conf = id_score_text(d.label_confidence);
                    let has_audio = d.has_audio.unwrap_or(false) || d.snippet_path.is_some();
                    let eid = d.event_id.clone();
                    view! {
                        <tr>
                            <td class="mono">{age}</td>
                            <td>{node}</td>
                            <td><span class="conf-pill">{conf}</span></td>
                            <td>
                                {if has_audio {
                                    view! {
                                        <DetectionAudioActions event_id=eid />
                                    }.into_any()
                                } else {
                                    view! { <AnalyzeWithoutAudio event_id=eid /> }.into_any()
                                }}
                            </td>
                        </tr>
                    }
                }).collect_view()}
            </tbody>
        </table>
    }
}

/// A call without a clip still has its scores, location evidence and review.
#[component]
fn AnalyzeWithoutAudio(event_id: String) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let page_address = audio_analysis_href(&event_id);
    view! {
        <span class="muted">"No audio "</span>
        <button class="btn-sm" on:click=move |_| {
            state.audio_drawer_detection_id.set(Some(event_id.clone()));
            state.audio_drawer_track_id.set(None);
            state.audio_drawer_open.set(true);
        }>
            "Analyze"
        </button>
        <A href=page_address attr:title="Open the analysis page">
            <span class="btn-sm">"⤢"</span>
        </A>
    }
}

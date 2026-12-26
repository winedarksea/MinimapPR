use crate::analysis_filters::{AnalysisPeriod, CalendarDay, RollingWindow};
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::count_basis::call_total_text;
use crate::pages::analysis::filter_address::{shared_request_parameters, AnalysisFilters, AnalysisPage};
use crate::pages::analysis::hour_headings::{date_and_minute, hour_headings, HourHeading};
use leptos::prelude::*;
use serde::Deserialize;

const NARROWEST_HOUR_COLUMN: &str = "28px";
/// Room for "−05:00" under a repeated hour.
const NARROWEST_HOUR_COLUMN_WITH_OFFSET: &str = "40px";

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct DailyResponse {
    mode: String,
    tz: String,
    /// The current date in `tz`.
    today: String,
    start: String,
    end: String,
    /// Local start of every bucket with its offset; as many as each row of
    /// `counts`: 23 to 25 for a calendar day.
    bucket_starts: Vec<String>,
    /// The most heard of `label_count` labels.
    labels: Vec<String>,
    label_count: u32,
    /// The calls of all labels, shown or not.
    total: u32,
    counts: Vec<Vec<u32>>,
    label_totals: Vec<u32>,
    bucket_totals: Vec<u32>,
}

impl DailyResponse {
    fn period_text(&self) -> String {
        if self.mode == "calendar" {
            let day = self.start.get(..10).unwrap_or(&self.start);
            format!("{day} · time zone {}", self.tz)
        } else {
            let (start, end) = (date_and_minute(&self.start), date_and_minute(&self.end));
            format!("Last {} hours, {start} to {end} · time zone {}", self.bucket_starts.len(), self.tz)
        }
    }
}

/// Detections per label and hour: the 24 hours up to now, or one local day
/// (`day=` in the address). A CSS grid for accessibility and simple layout.
#[component]
pub fn DailyDetectionsView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let request_address = Memo::new(move |_| {
        filters.is_open(AnalysisPage::Daily).then(|| {
            let values = filters.values();
            let period = match values.period {
                AnalysisPeriod::Rolling(_) => "hours=24".to_string(),
                AnalysisPeriod::Day(day) => format!("date={}", day.as_iso()),
            };
            format!("/api/v1/analytics/daily?{period}{}", shared_request_parameters(&values))
        })
    });
    let answer = load_analysis_answer::<DailyResponse>(request_address);

    // The server's, because the zone need not be the browser's. Kept while the next answer loads.
    let today = RwSignal::new(None::<CalendarDay>);
    Effect::new(move |_| {
        if let AnalysisAnswer::Loaded(daily) = answer.get() {
            today.set(CalendarDay::from_iso(&daily.today));
        }
    });

    let chosen_day = move || match filters.values().period {
        AnalysisPeriod::Day(day) => Some(day),
        AnalysisPeriod::Rolling(_) => None,
    };
    let previous_day = move || chosen_day().or(today.get()).and_then(CalendarDay::previous);
    let show = move |period| filters.change(|values| values.period = period);
    let show_now = move || show(AnalysisPeriod::Rolling(RollingWindow::OneDay));
    let on_previous = move |_| {
        if let Some(day) = previous_day() {
            show(AnalysisPeriod::Day(day));
        }
    };
    let on_next = move |_| match chosen_day().and_then(CalendarDay::next) {
        Some(day) if today.get().is_none_or(|today| day < today) => show(AnalysisPeriod::Day(day)),
        _ => show_now(),
    };

    view! {
        <div class="daily-view">
            <div class="daily-toolbar">
                <button
                    class="btn-sm"
                    on:click=on_previous
                    disabled=move || previous_day().is_none()
                    title="Show the calendar day before"
                >
                    "◀ Prev day"
                </button>
                <button
                    class="btn-sm"
                    on:click=move |_| show_now()
                    disabled=move || chosen_day().is_none()
                    title="Rolling 24 hours ending now"
                >
                    "Today (rolling 24h)"
                </button>
                <button
                    class="btn-sm"
                    on:click=on_next
                    disabled=move || chosen_day().is_none()
                    title="Show the calendar day after"
                >
                    "Next day ▶"
                </button>
                <span class="daily-window-label">
                    {move || match answer.get() {
                        AnalysisAnswer::Loaded(daily) => daily.period_text(),
                        AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => "—".into(),
                    }}
                </span>
                <span class="analysis-count-summary">
                    {move || match answer.get() {
                        AnalysisAnswer::Loaded(daily) => {
                            call_total_text(daily.total, daily.label_count, daily.labels.len())
                        }
                        AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => String::new(),
                    }}
                </span>
                <span
                    class="daily-loading"
                    class:visible=move || answer.with(|answer| *answer == AnalysisAnswer::Loading)
                >"loading…"</span>
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>

            {move || match answer.get() {
                AnalysisAnswer::Loading => view! { <div class="empty-state">"Loading…"</div> }.into_any(),
                AnalysisAnswer::Failed(_) => ().into_any(),
                AnalysisAnswer::Loaded(daily) if daily.labels.is_empty() => {
                    view! { <div class="empty-state">"No detections in this period"</div> }.into_any()
                }
                AnalysisAnswer::Loaded(daily) => view! { <DailyMatrix data=daily /> }.into_any(),
            }}
        </div>
    }
}

/// Date, hour and offset, for the texts that have room for them.
fn hour_name(headings: &[HourHeading], index: usize) -> String {
    headings.get(index).map(|heading| heading.full.clone()).unwrap_or_default()
}

#[component]
fn DailyMatrix(data: DailyResponse) -> impl IntoView {
    let headings = hour_headings(&data.bucket_starts);
    let max_bucket_total = data.bucket_totals.iter().copied().max().unwrap_or(1).max(1);
    let max_cell = data
        .counts
        .iter()
        .flatten()
        .copied()
        .max()
        .unwrap_or(1)
        .max(1);
    let narrowest_column = if headings.iter().any(|heading| heading.offset.is_some()) {
        NARROWEST_HOUR_COLUMN_WITH_OFFSET
    } else {
        NARROWEST_HOUR_COLUMN
    };
    let grid_cols = format!("repeat({}, minmax({narrowest_column}, 1fr))", headings.len());
    let counts = data.counts.clone();
    let labels = data.labels.clone();
    let label_totals = data.label_totals.clone();
    let bucket_totals = data.bucket_totals.clone();

    view! {
        <div class="daily-card card">
            // Histogram row — aligned to the same grid as the matrix.
            <div class="daily-grid-wrap">
                <div class="daily-grid-row daily-histogram" style:grid-template-columns=grid_cols.clone()>
                    {bucket_totals.iter().enumerate().map(|(i, total)| {
                        let t = *total;
                        let frac = (t as f64) / (max_bucket_total as f64);
                        let h = (frac * 56.0).max(if t > 0 { 2.0 } else { 0.0 });
                        let title = format!("{}: {} detections", hour_name(&headings, i), t);
                        view! {
                            <div class="hist-cell" title=title>
                                <div class="hist-bar" style:height=format!("{:.0}px", h)></div>
                            </div>
                        }
                    }).collect_view()}
                </div>

                // Hour axis row.
                <div class="daily-grid-row daily-hour-axis" style:grid-template-columns=grid_cols.clone()>
                    {headings.iter().map(|heading| view! {
                        <span class="hour-tick" title=heading.full.clone()>
                            {heading.clock.clone()}
                            {heading.offset.clone().map(|offset| view! { <span class="hour-offset">{offset}</span> })}
                        </span>
                    }).collect_view()}
                </div>

                // Matrix rows (one per label).
                {labels.iter().enumerate().map(|(row, label)| {
                    let label = label.clone();
                    let lbl_total = label_totals.get(row).copied().unwrap_or(0);
                    let row_data = counts.get(row).cloned().unwrap_or_default();
                    let cols_fmt = format!("120px {}", grid_cols);
                    view! {
                        <div class="daily-grid-row daily-matrix-row" style:grid-template-columns=cols_fmt>
                            <div class="daily-label-cell">
                                <span class="daily-label">{label.clone()}</span>
                                <span class="daily-label-total mono">{lbl_total}</span>
                            </div>
                            {row_data.iter().enumerate().map(|(col, count)| {
                                let c = *count;
                                let intensity = if max_cell > 0 { (c as f64 / max_cell as f64).clamp(0.0, 1.0) } else { 0.0 };
                                let alpha = if c == 0 { 0.0 } else { (0.18 + intensity * 0.82).min(1.0) };
                                let hour = hour_name(&headings, col);
                                let lbl = label.clone();
                                let aria = format!("label {lbl} hour {hour} count {c}");
                                let title = format!("{lbl} · {hour} · {c}");
                                view! {
                                    <button
                                        class="daily-cell"
                                        class:zero=move || c == 0
                                        aria-label=aria
                                        title=title
                                        style:--cell-alpha=format!("{:.3}", alpha)
                                    >
                                        {if c > 0 { Some(view! { <span class="cell-count mono">{c}</span> }) } else { None }}
                                    </button>
                                }
                            }).collect_view()}
                        </div>
                    }
                }).collect_view()}
            </div>
        </div>
    }
}

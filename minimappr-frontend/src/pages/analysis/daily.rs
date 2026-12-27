use crate::analysis_filters::{AnalysisPeriod, CalendarDay, RollingWindow};
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::count_basis::{basis_name, call_total_text};
use crate::pages::analysis::daily_matrix::DailyMatrix;
use crate::pages::analysis::filter_address::{shared_request_parameters, AnalysisFilters, AnalysisPage};
use crate::pages::analysis::hour_headings::date_and_minute;
use crate::pages::analysis::loading_notice::LoadingNotice;
use leptos::prelude::*;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DailyResponse {
    mode: String,
    tz: String,
    /// The current date in `tz`.
    today: String,
    pub start: String,
    pub end: String,
    /// Local start of every bucket with its offset; as many as each row of
    /// `counts`: 23 to 25 for a calendar day.
    pub bucket_starts: Vec<String>,
    /// The most heard of `label_count` labels.
    pub labels: Vec<String>,
    label_count: u32,
    /// The calls of all labels, shown or not.
    total: u32,
    pub counts: Vec<Vec<u32>>,
    pub label_totals: Vec<u32>,
    pub bucket_totals: Vec<u32>,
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
                <span class="daily-filter-summary">
                    {move || {
                        let values = filters.values();
                        let classifier = values.classifier.map(|name| format!("classifier {name}"));
                        format!("{} · {}", classifier.as_deref().unwrap_or("all classifiers"), basis_name(values.basis).to_lowercase())
                    }}
                </span>
                <span
                    class="daily-loading"
                    class:visible=move || answer.with(|answer| *answer == AnalysisAnswer::Loading)
                >"loading…"</span>
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>

            {move || match answer.get() {
                AnalysisAnswer::Loading => view! { <div class="empty-state"><LoadingNotice slow_text=" The server needs longer than usual." /></div> }.into_any(),
                AnalysisAnswer::Failed(_) => ().into_any(),
                AnalysisAnswer::Loaded(daily) if daily.labels.is_empty() => {
                    view! { <div class="empty-state">"No detections in this period"</div> }.into_any()
                }
                AnalysisAnswer::Loaded(daily) => view! { <DailyMatrix filters values=filters.values() data=daily /> }.into_any(),
            }}
        </div>
    }
}

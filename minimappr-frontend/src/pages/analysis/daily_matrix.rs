//! Calls per label and hour. Every count is a link to exactly its calls.

use crate::analysis_filters::{AnalysisFilterValues, AnalysisPeriod, TimeSpan};
use crate::pages::analysis::daily::DailyResponse;
use crate::pages::analysis::filter_address::AnalysisFilters;
use crate::pages::analysis::hour_headings::{date_spans, hour_headings, HourHeading};
use crate::pages::analysis::links::{calls_address, label_heatmap_address, label_history_address, AddressLink};
use crate::pages::analysis::keyboard_place::wait_until_in_document;
use crate::shell::phone_window::is_phone_window;
use leptos::prelude::*;
use leptos::task::spawn_local;

const NARROWEST_HOUR_COLUMN: &str = "28px";
/// Room for "−05:00" under a repeated hour.
const NARROWEST_HOUR_COLUMN_WITH_OFFSET: &str = "40px";
const HOUR_TOTAL_BAR_HEIGHT_PX: f64 = 56.0;
/// A full date needs three of the narrowest columns.
const FEWEST_HOURS_FOR_A_FULL_DATE: usize = 3;
/// How much of the primary colour a cell gets. Above the brightest, the count is
/// no longer readable (4.5 : 1) in the dark theme.
const DIMMEST_CELL: f64 = 0.10;
const BRIGHTEST_CELL: f64 = 0.45;

pub fn call_count_text(count: u32) -> String {
    format!("{count} {}", if count == 1 { "call" } else { "calls" })
}

fn cell_brightness(count: u32, highest_count: u32) -> f64 {
    let share = f64::from(count) / f64::from(highest_count.max(1));
    DIMMEST_CELL + share.clamp(0.0, 1.0) * (BRIGHTEST_CELL - DIMMEST_CELL)
}

/// The bucket's own instants: the two 01:00 hours of an autumn day differ by offset only.
fn span_of_bucket(data: &DailyResponse, index: usize) -> Option<TimeSpan> {
    Some(TimeSpan {
        start: data.bucket_starts.get(index)?.clone(),
        end: data.bucket_starts.get(index + 1).unwrap_or(&data.end).clone(),
    })
}

/// The filters of links to the same calls as a row. The rolling 24 hours are whole
/// clock hours, so `window=24h`, counted from this minute, would be another period.
fn values_of_whole_rows(values: &AnalysisFilterValues, data: &DailyResponse) -> AnalysisFilterValues {
    let time_span = match values.period {
        AnalysisPeriod::Rolling(_) => Some(whole_period(data)),
        AnalysisPeriod::Day(_) => None,
    };
    AnalysisFilterValues { time_span, ..values.clone() }
}

fn whole_period(data: &DailyResponse) -> TimeSpan {
    TimeSpan { start: data.start.clone(), end: data.end.clone() }
}

#[component]
pub fn DailyMatrix(filters: AnalysisFilters, values: AnalysisFilterValues, data: DailyResponse) -> impl IntoView {
    let headings = hour_headings(&data.bucket_starts);
    let narrowest_column = if headings.iter().any(|heading| heading.offset.is_some()) {
        NARROWEST_HOUR_COLUMN_WITH_OFFSET
    } else {
        NARROWEST_HOUR_COLUMN
    };
    let columns = format!("var(--daily-label-column) repeat({}, minmax({narrowest_column}, 1fr))", headings.len());
    let highest_hour_total = data.bucket_totals.iter().copied().max().unwrap_or(0).max(1);
    let highest_count = data.counts.iter().flatten().copied().max().unwrap_or(0);
    let dates = date_spans(&data.bucket_starts);
    let row_values = values_of_whole_rows(&values, &data);
    let card = NodeRef::<leptos::html::Div>::new();
    let grid = NodeRef::<leptos::html::Div>::new();
    show_newest_hours_on_a_phone(grid);
    filters.focus_followed_link_when_shown(card);

    view! {
        <div class="daily-card card" node_ref=card>
            <div class="daily-grid-wrap" node_ref=grid>
                <div class="daily-grid-row daily-histogram" style:grid-template-columns=columns.clone()>
                    <span></span>
                    {data.bucket_totals.iter().zip(&headings).map(|(&total, heading)| {
                        let share = f64::from(total) / f64::from(highest_hour_total);
                        let height = (share * HOUR_TOTAL_BAR_HEIGHT_PX).max(if total > 0 { 2.0 } else { 0.0 });
                        view! {
                            <div class="hist-cell" title=format!("{}: {} of all labels", heading.full, call_count_text(total))>
                                <div class="hist-bar" style:height=format!("{height:.0}px")></div>
                            </div>
                        }
                    }).collect_view()}
                </div>

                <div class="daily-axis">
                    // One date is named above the matrix already.
                    {(dates.len() > 1).then(|| view! {
                        <div class="daily-grid-row daily-date-axis" style:grid-template-columns=columns.clone()>
                            <span></span>
                            {dates.iter().map(|(date, hours)| {
                                let has_room = *hours >= FEWEST_HOURS_FOR_A_FULL_DATE;
                                let text = if has_room { date.as_str() } else { date.get(5..).unwrap_or(date) };
                                view! {
                                    <span class="daily-date" title=date.clone() style:grid-column=format!("span {hours}")>
                                        {text.to_string()}
                                    </span>
                                }
                            }).collect_view()}
                        </div>
                    })}
                    <div class="daily-grid-row daily-hour-axis" style:grid-template-columns=columns.clone()>
                        <span></span>
                        {headings.iter().map(|heading| view! {
                            <span class="hour-tick" class:new-day=heading.starts_new_day title=heading.full.clone()>
                                {heading.clock.clone()}
                                {heading.offset.clone().map(|offset| view! { <span class="hour-offset">{offset}</span> })}
                            </span>
                        }).collect_view()}
                    </div>
                </div>

                {data.labels.iter().zip(&data.counts).enumerate().map(|(row, (label, counts))| {
                    let label_text = label.clone();
                    let total = data.label_totals.get(row).copied().unwrap_or(0);
                    view! {
                        <div class="daily-grid-row daily-matrix-row" style:grid-template-columns=columns.clone()>
                            <div class="daily-label-cell">
                                <AddressLink
                                    filters
                                    address=label_history_address(&row_values, label)
                                    attr:class="daily-label"
                                    attr:title=format!("History of {label}")
                                >{label_text}</AddressLink>
                                <AddressLink
                                    filters
                                    address=label_heatmap_address(&row_values, label)
                                    attr:class="daily-label-map"
                                    attr:aria-label=format!("Heatmap of {label}")
                                >"Map"</AddressLink>
                                <AddressLink
                                    filters
                                    address=calls_address(&values, label, Some(whole_period(&data)))
                                    attr:class="daily-label-total mono"
                                    attr:aria-label=format!("{label}, whole period, {}", call_count_text(total))
                                >{total}</AddressLink>
                            </div>
                            {counts.iter().zip(&headings).enumerate().map(|(column, (&count, heading))| {
                                let address = span_of_bucket(&data, column).map(|span| calls_address(&values, label, Some(span)));
                                view! { <HourCell filters label=label.clone() heading=heading.clone() count highest_count address /> }
                            }).collect_view()}
                        </div>
                    }
                }).collect_view()}
            </div>
        </div>
    }
}

/// A phone has room for a few of the hours. Before the focus goes to a followed link, which may
/// scroll elsewhere.
fn show_newest_hours_on_a_phone(grid: NodeRef<leptos::html::Div>) {
    Effect::new(move |_| {
        let Some(grid) = grid.get().filter(|_| is_phone_window()) else { return };
        let while_page_is_open = StoredValue::new(()); // Goes with the page.
        spawn_local(async move {
            if wait_until_in_document(&grid, || while_page_is_open.try_get_value().is_none()).await {
                grid.set_scroll_left(grid.scroll_width());
            }
        });
    });
}

/// `address`: the calls of this hour. An empty hour opens nothing, so it is no link.
#[component]
fn HourCell(
    filters: AnalysisFilters,
    label: String,
    heading: HourHeading,
    count: u32,
    highest_count: u32,
    address: Option<String>,
) -> impl IntoView {
    let title = format!("{label} · {} · {}", heading.full, call_count_text(count));
    match address.filter(|_| count > 0) {
        Some(address) => view! {
            <AddressLink
                filters
                address
                attr:class=if heading.starts_new_day { "daily-cell new-day" } else { "daily-cell" }
                attr:style=format!("--cell-alpha:{:.3}", cell_brightness(count, highest_count))
                attr:aria-label=format!("{label}, {}, {}", heading.full, call_count_text(count))
                attr:title=title
            ><span class="cell-count mono">{count}</span></AddressLink>
        }.into_any(),
        None => view! { <span class="daily-cell zero" class:new-day=heading.starts_new_day title=title></span> }.into_any(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_covers_its_own_bucket() {
        let data: DailyResponse = serde_json::from_value(serde_json::json!({
            "mode": "calendar", "tz": "America/Chicago", "today": "2026-12-02",
            "start": "2026-11-01T01:00:00-05:00", "end": "2026-11-01T02:00:00-06:00",
            "bucket_starts": ["2026-11-01T01:00:00-05:00", "2026-11-01T01:00:00-06:00"],
            "labels": [], "label_count": 0, "total": 0, "counts": [], "label_totals": [], "bucket_totals": [0, 0],
        }))
        .unwrap();
        let span = |start: &str, end: &str| Some(TimeSpan { start: start.to_string(), end: end.to_string() });
        assert_eq!(span_of_bucket(&data, 0), span("2026-11-01T01:00:00-05:00", "2026-11-01T01:00:00-06:00"));
        assert_eq!(span_of_bucket(&data, 1), span("2026-11-01T01:00:00-06:00", "2026-11-01T02:00:00-06:00"));
        assert_eq!(span_of_bucket(&data, 2), None);
    }

    #[test]
    fn brightness_stays_where_the_count_is_readable() {
        assert!((cell_brightness(100, 100) - BRIGHTEST_CELL).abs() < 1e-9);
        assert!(cell_brightness(1, 1_000_000) >= DIMMEST_CELL);
    }
}

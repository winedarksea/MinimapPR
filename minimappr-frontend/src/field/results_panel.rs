//! Accepted calls: the newest one heard here, this run's list, and earlier
//! runs' calls marked previous. Raw guesses are in Diagnostics only.

use leptos::prelude::*;
use wasm_bindgen::JsValue;

use super::field_results::FieldResult;
use super::field_signals::FieldSignals;
use super::results_feed::label_name;
use crate::event_text::{age_text, id_score_text};
use crate::panels::live_clock::ticking_now_ms;

const NANOSECONDS_PER_MILLISECOND: f64 = 1_000_000.0;

/// Local "14:03:21"; the full date and time are in `datetime`.
fn clock_time_text(unix_milliseconds: f64) -> String {
    let date = js_sys::Date::new(&JsValue::from_f64(unix_milliseconds));
    format!("{:02}:{:02}:{:02}", date.get_hours(), date.get_minutes(), date.get_seconds())
}

fn iso_time_text(unix_milliseconds: f64) -> String {
    String::from(js_sys::Date::new(&JsValue::from_f64(unix_milliseconds)).to_iso_string())
}

#[component]
fn ResultTime(unix_milliseconds: f64) -> impl IntoView {
    view! { <time datetime=iso_time_text(unix_milliseconds)>{clock_time_text(unix_milliseconds)}</time> }
}

/// Apart from the rest of the newest call, which is announced: a screen reader
/// must not repeat it every second.
#[component]
fn NewestAge(heard_at_unix_milliseconds: f64, now_ms: ReadSignal<f64>) -> impl IntoView {
    let heard_at_ns = (heard_at_unix_milliseconds * NANOSECONDS_PER_MILLISECOND) as i64;
    view! {
        <p class="field-newest-age" data-testid="newest-age" aria-live="off">
            {move || format!("Heard {}", age_text(Some(heard_at_ns), now_ms.get()))}
        </p>
    }
}

#[component]
fn ResultDetails(result: FieldResult) -> impl IntoView {
    view! {
        <span class="field-result-details">
            {id_score_text(Some(f64::from(result.score)))} " · " {result.source.time_description()} " "
            <ResultTime unix_milliseconds=result.unix_milliseconds />
        </span>
    }
}

#[component]
fn ResultRow(result: FieldResult, previous: bool) -> impl IntoView {
    view! {
        <li class:field-result-previous=previous>
            <strong>{label_name(result.label_row)}</strong>
            {previous.then(|| view! { <span class="field-previous-tag">"previous"</span> })}
            <ResultDetails result=result />
        </li>
    }
}

/// What to say while this run has no call of its own yet.
fn waiting_text(signals: FieldSignals) -> &'static str {
    if !signals.capture_running.get() {
        "Not listening."
    } else if signals.identification_problem.get().is_some() {
        "Listening, but calls are not being identified. See the problem above."
    } else if signals.birdnet_load_report.get().is_none() {
        "Listening. The bird model is still loading."
    } else {
        "Listening. No call identified since Start."
    }
}

#[component]
pub fn ResultsPanel() -> impl IntoView {
    let signals = expect_context::<FieldSignals>();
    let now_ms = ticking_now_ms();
    // The names come from the label table, which can load after a peer's call.
    let results_with_names = move || {
        signals.birdnet_label_count.track();
        signals.results.get()
    };
    let newest = move || match results_with_names().newest_heard_by_this_phone(signals.listening_run.get()) {
        Some(result) => view! {
            <p>{move || if signals.capture_running.get() { "Last call heard" } else { "Listening stopped. Last call heard before that:" }}</p>
            <p class="field-newest-name">{label_name(result.label_row)}</p>
            <NewestAge heard_at_unix_milliseconds=result.unix_milliseconds now_ms=now_ms />
            <ResultDetails result=result />
        }
        .into_any(),
        None => view! { <p>{move || waiting_text(signals)}</p> }.into_any(),
    };
    let this_run = move || {
        results_with_names()
            .of_run(signals.listening_run.get())
            .into_iter()
            .map(|result| view! { <ResultRow result=result previous=false /> })
            .collect_view()
    };
    let previous = move || {
        let earlier = results_with_names().before_run(signals.listening_run.get());
        (!earlier.is_empty()).then(|| {
            view! {
                <h3>"Previous: before the last Start"</h3>
                <ul class="field-results" data-testid="previous-results">
                    {earlier.into_iter().map(|result| view! { <ResultRow result=result previous=true /> }).collect_view()}
                </ul>
            }
        })
    };
    view! {
        <section class="field-card" data-testid="field-results">
            <h2>"Calls"</h2>
            <div class="field-newest" data-testid="newest-result" aria-live="polite">{newest}</div>
            <ul class="field-results" data-testid="detection-feed">{this_run}</ul>
            {previous}
        </section>
    }
}

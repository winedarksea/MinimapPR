//! Accepted results: the newest one heard here, this run's list, and earlier
//! runs' marked previous. The page calls them sounds: the model knows more
//! than birds. Raw guesses are in Diagnostics only.

use leptos::prelude::*;
use wasm_bindgen::JsValue;

use super::field_results::FieldResult;
use super::field_signals::FieldSignals;
use super::results_feed::label_name;
use super::heard_age::own_clock_age_text;
use crate::event_text::id_score_text;
use crate::panels::live_clock::ticking_now_ms;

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
    view! {
        <p class="field-newest-age" data-testid="newest-age" aria-live="off">
            {move || format!("Heard {}", own_clock_age_text(heard_at_unix_milliseconds, now_ms.get()))}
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
fn ResultRow(result: FieldResult, previous: bool, now_ms: ReadSignal<f64>) -> impl IntoView {
    let received_at = (!result.source.is_this_phone()).then_some(result.unix_milliseconds);
    view! {
        <li class:field-result-previous=previous>
            <strong>{label_name(result.label_row)}</strong>
            {previous.then(|| view! { <span class="field-previous-tag">"previous"</span> })}
            <ResultDetails result=result />
            {received_at.map(|received_at| view! {
                <span class="field-result-details">{move || format!("Received {}", own_clock_age_text(received_at, now_ms.get()))}</span>
            })}
        </li>
    }
}

/// What to say while this phone has identified nothing in this run. Rows from
/// other phones may stand below; this must not read as if there were none.
fn waiting_text(signals: FieldSignals) -> String {
    let others_are_listed = signals.results.with(|results| results.has_received_sounds(signals.listening_run.get()));
    let this_phone = if !signals.capture_running.get() {
        "This phone is not listening."
    } else if signals.identification_problem.get().is_some() {
        "Listening, but sounds are not being identified. See the problem above."
    } else if signals.birdnet_load_report.get().is_none() {
        "Listening. The sound model is still loading."
    } else {
        if others_are_listed { "Listening. This phone has identified no sound since Start." } else { "Listening. No sound identified since Start." }
    };
    if others_are_listed { format!("{this_phone} The sounds below came from other phones.") } else { this_phone.to_string() }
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
            <p>{move || if signals.capture_running.get() { "Last sound identified" } else { "Listening stopped. Last sound identified before that:" }}</p>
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
            .map(|result| view! { <ResultRow result=result previous=false now_ms=now_ms /> })
            .collect_view()
    };
    let previous = move || {
        let earlier = results_with_names().before_run(signals.listening_run.get());
        (!earlier.is_empty()).then(|| {
            view! {
                <h3>"Previous: before the last Start"</h3>
                <ul class="field-results" data-testid="previous-results">
                    {earlier.into_iter().map(|result| view! { <ResultRow result=result previous=true now_ms=now_ms /> }).collect_view()}
                </ul>
            }
        })
    };
    view! {
        <section class="field-card" data-testid="field-results">
            <h2>"Sounds"</h2>
            <div class="field-newest" data-testid="newest-result" aria-live="polite">{newest}</div>
            <ul class="field-results" data-testid="detection-feed">{this_run}</ul>
            {previous}
        </section>
    }
}

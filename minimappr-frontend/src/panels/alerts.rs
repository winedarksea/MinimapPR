use crate::api::HANDLED_ALERT_LIST_LIMIT;
use crate::event_text::{age_class, age_text};
use crate::live_status::open_alerts::open_alert_count_memo;
use crate::panels::alert_audio::AlertAudio;
pub use crate::panels::alert_filter::AlertFilter;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{begin_cop_hover_while_moving, end_cop_hover_with_the_row, row_record_memo};
use crate::panels::row_focus::keep_focus_while_rows_move;
use crate::ptz_messages::describe_camera_alert;
use crate::state::alert_feed::{alert_status, is_open_alert};
use crate::state::{Alert, AppState, CopItemKind, PolledFeed};
use crate::ui::{
    alert_status_badge_class, cop_sidebar_element_id, is_cop_item_selected, severity_badge_class, short_id,
};
use crate::workspace::dock_section::{section_status_memo, FeedNotice, UnreadableRecordsNotice};
use crate::workspace::section_status::SectionStatus;
use leptos::prelude::*;
use std::collections::{HashMap, VecDeque};
use wasm_bindgen_futures::spawn_local;

const STALE_AFTER_SECONDS: f64 = 60.0;
const LOST_AFTER_SECONDS: f64 = 300.0;

fn alert_severity(alert: &Alert) -> &str {
    alert.severity.as_deref().unwrap_or("normal")
}

fn alert_sort_rank(alert: &Alert) -> (u8, u8, i64) {
    let status_rank = match alert_status(alert) {
        "sent" => 0,
        "action_failed" => 1,
        "acknowledged" => 2,
        "dismissed" => 3,
        _ => 4,
    };
    let severity_rank = match alert_severity(alert) {
        "critical" => 0,
        "high" => 1,
        "medium" | "warn" => 2,
        "low" | "normal" => 3,
        _ => 4,
    };
    (
        status_rank,
        severity_rank,
        -alert.triggered_ns.unwrap_or_default(),
    )
}

fn alert_card_severity_class(severity: &str) -> &'static str {
    match severity {
        "critical" => "severity-critical",
        "high" => "severity-high",
        "medium" | "warn" => "severity-medium",
        "low" => "severity-low",
        "normal" => "severity-info",
        _ => "severity-neutral",
    }
}

/// The alerts to list, in order, each with a key that stays the same between polls.
/// An alert from a handler without a row id has none, so its key is made from what it says.
fn alert_rows(alerts: &VecDeque<Alert>, filter: AlertFilter) -> Vec<(String, Alert)> {
    let mut listed: Vec<Alert> =
        alerts.iter().filter(|alert| filter.matches(alert)).cloned().collect();
    listed.sort_by_key(alert_sort_rank);
    let mut unsaved_alerts_by_content: HashMap<String, usize> = HashMap::new();
    listed
        .into_iter()
        .map(|alert| {
            if !alert.alert_id.is_empty() {
                return (format!("id:{}", alert.alert_id), alert);
            }
            let content = format!("{:?}:{:?}:{:?}", alert.triggered_ns, alert.rule_name, alert.message);
            let occurrence = unsaved_alerts_by_content.entry(content.clone()).or_default();
            *occurrence += 1;
            (format!("unsaved:{occurrence}:{content}"), alert)
        })
        .collect()
}

fn update_alert_status_signal(state: &AppState, alert_id: &str, next_status: String) {
    state.alerts.update(|alerts| {
        if let Some(existing) = alerts.iter_mut().find(|item| item.alert_id == alert_id) {
            existing.status = Some(next_status);
        }
    });
}

#[component]
pub fn AlertsPane(active_filter: RwSignal<AlertFilter>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let alerts = state.alerts;
    let now_ms = ticking_now_ms();
    let rows = Memo::new(move |_| alerts.with(|alerts| alert_rows(alerts, active_filter.get())));
    let open_alerts = open_alert_count_memo(&state);
    let missing_rows_text = Memo::new(move |_| {
        active_filter.get().shows_open_alerts().then(|| open_alerts.with(|count| count.missing_rows_text())).flatten()
    });
    let counted_rows = |is_counted: fn(&Alert) -> bool| {
        Signal::derive(move || alerts.with(|alerts| alerts.iter().filter(|alert| is_counted(alert)).count()))
    };
    let open_status = section_status_memo(Some(PolledFeed::Alerts), counted_rows(is_open_alert));
    let handled_status = section_status_memo(Some(PolledFeed::HandledAlerts), counted_rows(|alert| !is_open_alert(alert)));
    // An empty list says "none" only when every feed that fills it has answered.
    let empty_text = move || {
        let filter = active_filter.get();
        let statuses = [(filter.shows_open_alerts(), open_status.get()), (filter.shows_handled_alerts(), handled_status.get())];
        let mut shown_statuses = statuses.into_iter().filter(|(is_shown, _)| *is_shown).map(|(_, status)| status);
        match shown_statuses.find(|status| !matches!(status, SectionStatus::Empty | SectionStatus::HasItems)) {
            Some(SectionStatus::Loading) => "Loading…".to_string(),
            Some(_) => "Nothing to show from the last refresh; there may be newer alerts".to_string(),
            None => filter.none_text(),
        }
    };
    let critical_count = move || {
        alerts.with(|alerts| {
            alerts
                .iter()
                .filter(|alert| is_open_alert(alert) && matches!(alert_severity(alert), "critical" | "high"))
                .count()
        })
    };

    view! {
        <div class="tab-pane alerts-triage-pane">
            <div class="alert-triage-toolbar">
                // The number of open alerts is in the heading of the section.
                {move || (critical_count() > 0).then(|| view! {
                    <div class="alert-triage-counters">
                        <span class="tone-badge danger">{format!("{} open critical or high", critical_count())}</span>
                    </div>
                })}
                <div class="alert-filter-row" role="tablist" aria-label="Alert filters">
                    <AlertFilterButton filter=AlertFilter::Open active_filter />
                    <AlertFilterButton filter=AlertFilter::Sent active_filter />
                    <AlertFilterButton filter=AlertFilter::ActionFailed active_filter />
                    <AlertFilterButton filter=AlertFilter::Acked active_filter />
                    <AlertFilterButton filter=AlertFilter::Dismissed active_filter />
                    <AlertFilterButton filter=AlertFilter::All active_filter />
                </div>
            </div>
            {move || missing_rows_text.get().map(|text| view! { <p class="list-scope-note" role="note">{text}</p> })}
            // The open alerts have theirs under the heading of the section.
            <Show when=move || active_filter.get().shows_handled_alerts()>
                <p class="list-scope-note" role="note">
                    {format!("Of the handled alerts, only the newest {HANDLED_ALERT_LIST_LIMIT} are listed.")}
                </p>
                <FeedNotice feed=PolledFeed::HandledAlerts status=handled_status />
                <UnreadableRecordsNotice feed=PolledFeed::HandledAlerts />
            </Show>

            <Show
                when=move || rows.with(|rows| !rows.is_empty())
                fallback=move || view! { <div class="empty-state">{empty_text}</div> }
            >
                <div class="alert-stack">
                    <For
                        each=move || {
                            keep_focus_while_rows_move();
                            rows.get()
                        }
                        key=|(row_key, _)| row_key.clone()
                        children=move |(row_key, alert)| view! { <AlertCard row_key alert rows now_ms /> }
                    />
                </div>
            </Show>
        </div>
    }
}

#[component]
fn AlertFilterButton(filter: AlertFilter, active_filter: RwSignal<AlertFilter>) -> impl IntoView {
    view! {
        <button
            type="button"
            class=move || {
                if active_filter.get() == filter {
                    "btn-sm active"
                } else {
                    "btn-sm"
                }
            }
            aria-selected=move || (active_filter.get() == filter).to_string()
            on:click=move |_| active_filter.set(filter)
        >
            {filter.label()}
        </button>
    }
}

/// The card stays while polls renew its alert, so a pending action, its error and the
/// keyboard focus survive them; only the text is rebuilt when the alert changed.
#[component]
fn AlertCard(
    row_key: String,
    alert: Alert,
    rows: Memo<Vec<(String, Alert)>>,
    now_ms: ReadSignal<f64>,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let selected_cop_item = state.selected_cop_item;
    let is_pending = RwSignal::new(false);
    let error_message = RwSignal::new(None::<String>);

    let alert_id = alert.alert_id.clone();
    // Without a row id there is nothing to select or to send a status for.
    let has_row_id = !alert_id.is_empty();
    let row_element_id = has_row_id.then(|| cop_sidebar_element_id(CopItemKind::Alert, &alert_id));
    end_cop_hover_with_the_row(&state, CopItemKind::Alert, &alert_id);
    let record = row_record_memo(alert, move || {
        rows.with(|rows| rows.iter().find(|(key, _)| *key == row_key).map(|(_, alert)| alert.clone()))
    });
    let is_actionable = Memo::new(move |_| has_row_id && record.with(is_open_alert));
    let is_selected = {
        let alert_id = alert_id.clone();
        Memo::new(move |_| {
            has_row_id
                && selected_cop_item.with(|selection| is_cop_item_selected(selection, CopItemKind::Alert, &alert_id))
        })
    };

    let begin_hover = {
        let (state, alert_id) = (state.clone(), alert_id.clone());
        move || {
            if has_row_id {
                begin_cop_hover_while_moving(&state, CopItemKind::Alert, &alert_id);
            }
        }
    };
    let end_hover = {
        let (state, alert_id) = (state.clone(), alert_id.clone());
        move || state.end_cop_hover(CopItemKind::Alert, alert_id.clone())
    };
    let begin_focus = {
        let (state, alert_id) = (state.clone(), alert_id.clone());
        move || {
            if has_row_id {
                state.begin_cop_focus(CopItemKind::Alert, alert_id.clone());
            }
        }
    };
    let end_focus = {
        let (state, alert_id) = (state.clone(), alert_id.clone());
        move || state.end_cop_focus(CopItemKind::Alert, alert_id.clone())
    };
    let select = {
        let (state, alert_id) = (state.clone(), alert_id.clone());
        move |_| {
            if has_row_id {
                state.select_cop_item(CopItemKind::Alert, alert_id.clone());
            }
        }
    };

    let patch_status = move |next_status: &'static str, reason: Option<&'static str>| {
        if !is_actionable.get_untracked() || is_pending.get_untracked() {
            return;
        }

        let state = state.clone();
        let alert_id = alert_id.clone();
        is_pending.set(true);
        error_message.set(None);

        spawn_local(async move {
            // The card may be gone when the answer comes; then its own signals are too.
            match crate::api::patch_alert_status(&alert_id, next_status, reason).await {
                Ok(next_status) => update_alert_status_signal(&state, &alert_id, next_status),
                Err(error) => {
                    let _ = error_message.try_set(Some(error));
                }
            }
            let _ = is_pending.try_set(false);
        });
    };

    let acknowledge = {
        let patch_status = patch_status.clone();
        move |_| patch_status("acknowledged", None)
    };
    let dismiss = move |_| patch_status("dismissed", Some("dismissed from COP triage"));

    view! {
        <article
            id=row_element_id
            class=move || format!(
                "alert-card {}{}{}",
                record.with(|alert| alert_card_severity_class(alert_severity(alert))),
                if is_actionable.get() { " alert-live" } else { "" },
                if is_selected.get() { " cop-row-selected" } else { "" },
            )
            on:mousemove=move |_| begin_hover()
            on:mouseleave=move |_| end_hover()
            on:focusin=move |_| begin_focus()
            on:focusout=move |_| end_focus()
            on:click=select
        >
            <header class="alert-card-head">
                <div class="alert-card-titleblock">
                    // A button for the keyboard; its click is handled by the card.
                    <button
                        type="button"
                        class="alert-card-title alert-card-select"
                        aria-current=move || is_selected.get().then_some("true")
                    >
                        {move || record.with(|alert| alert.rule_name.clone()).unwrap_or_else(|| "Unnamed rule".to_string())}
                    </button>
                    <div class="alert-card-age">
                        <span class=move || age_class(
                            record.with(|alert| alert.triggered_ns), now_ms.get(), STALE_AFTER_SECONDS, LOST_AFTER_SECONDS,
                        )>
                            {move || age_text(record.with(|alert| alert.triggered_ns), now_ms.get())}
                        </span>
                        <span class="alert-card-destination">{move || record.with(alert_destination)}</span>
                    </div>
                </div>
                <div class="alert-card-badges">
                    <span class=move || record.with(|alert| severity_badge_class(alert_severity(alert)))>
                        {move || record.with(|alert| alert_severity(alert).to_string())}
                    </span>
                    <span class=move || record.with(|alert| alert_status_badge_class(alert_status(alert)))>
                        {move || record.with(|alert| alert_status(alert).replace('_', " "))}
                    </span>
                </div>
            </header>

            {move || record.with(alert_card_text)}

            <div class="alert-card-actions">
                <button
                    class="btn-sm btn-ack"
                    disabled=move || !is_actionable.get() || is_pending.get()
                    on:click=acknowledge
                >
                    {move || if is_pending.get() { "Working" } else { "Ack" }}
                </button>
                <button
                    class="btn-sm"
                    disabled=move || !is_actionable.get() || is_pending.get()
                    on:click=dismiss
                >
                    "Dismiss"
                </button>
            </div>

            {move || error_message.get().map(|error| view! { <div class="alert-card-error">{error}</div> })}
        </article>
    }
}

fn alert_destination(alert: &Alert) -> String {
    alert.destination.clone().unwrap_or_else(|| "cop".to_string())
}

/// What the alert says and what it can play. Rebuilt only when the alert changed.
fn alert_card_text(alert: &Alert) -> impl IntoView + use<> {
    let message = alert.message.clone().unwrap_or_else(|| "No operator detail".to_string());
    let camera_outcome = describe_camera_alert(&alert_destination(alert), &alert.payload);
    let payload_text = alert
        .payload
        .as_object()
        .filter(|fields| !fields.is_empty())
        .map(|_| alert.payload.to_string());

    view! {
        <p class="alert-card-message">{message}</p>
        {camera_outcome.map(|outcome| view! { <p class="alert-card-message">{outcome}</p> })}

        <div class="alert-evidence-grid">
            <EvidencePivots detection_id=alert.detection_id.clone() track_id=alert.track_id.clone() />
            <div class="alert-card-id-block">
                <span>"Alert"</span>
                <code class="alert-card-id">{short_id(&alert.alert_id, 18)}</code>
            </div>
        </div>

        <AlertAudio alert=alert.clone() />

        {payload_text.map(|payload| view! {
            <details class="alert-payload">
                <summary>"Payload"</summary>
                <code>{payload}</code>
            </details>
        })}
    }
}

#[component]
fn EvidencePivots(detection_id: Option<String>, track_id: Option<String>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let track_state = state.clone();

    let detection_button = detection_id.clone().map(|id| {
        let select_id = id.clone();
        view! {
            <button
                type="button"
                class="alert-evidence-chip"
                on:click=move |event| {
                    event.stop_propagation();
                    state.select_cop_item(CopItemKind::Detection, select_id.clone());
                }
            >
                <span>"Detection"</span>
                <code>{short_id(&id, 12)}</code>
            </button>
        }
    });

    let track_button = track_id.clone().map(|id| {
        let select_id = id.clone();
        view! {
            <button
                type="button"
                class="alert-evidence-chip"
                on:click=move |event| {
                    event.stop_propagation();
                    track_state.select_cop_item(CopItemKind::Track, select_id.clone());
                }
            >
                <span>"Track"</span>
                <code>{short_id(&id, 12)}</code>
            </button>
        }
    });

    view! {
        <div class="alert-evidence-pivots">
            {detection_button}
            {track_button}
            {if detection_id.is_none() && track_id.is_none() {
                view! { <span class="alert-evidence-missing">"No trigger reference in alert payload"</span> }.into_any()
            } else {
                ().into_any()
            }}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alert(id: &str, triggered_ns: i64, status: &str) -> Alert {
        serde_json::from_value(serde_json::json!({
            "id": id, "rule_id": "robin", "timestamp_ns": triggered_ns, "status": status,
        }))
        .unwrap()
    }

    #[test]
    fn row_keys_are_unique_and_do_not_depend_on_what_is_above() {
        let mut alerts = VecDeque::from([alert("a", 9, "sent"), alert("", 5, "sent"), alert("", 5, "sent")]);
        let keys = |alerts: &VecDeque<Alert>| -> Vec<String> {
            alert_rows(alerts, AlertFilter::Open).into_iter().map(|(key, _)| key).collect()
        };
        let before = keys(&alerts);
        assert_eq!(before.iter().collect::<std::collections::HashSet<_>>().len(), 3);
        alerts.push_front(alert("b", 10, "sent"));
        alerts.push_front(alert("c", 11, "dismissed"));
        assert_eq!(keys(&alerts)[1..], before);
    }
}

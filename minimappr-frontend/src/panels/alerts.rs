use crate::api::HANDLED_ALERT_LIST_LIMIT;
use crate::event_text::{age_class, age_text};
use crate::live_status::open_alerts::open_alert_count_memo;
use crate::panels::alert_actions::{use_alert_work, AlertActionMenu, StatusChange};
use crate::panels::alert_audio::AlertAudio;
pub use crate::panels::alert_filter::AlertFilter;
use crate::panels::alert_focus::FocusAfterHandling;
use crate::panels::alert_text::{alert_destination_text, alert_message, rule_outcome_text};
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{begin_cop_hover_while_moving, end_cop_hover_with_the_row, row_record_memo};
use crate::panels::row_focus::keep_focus_while_rows_move;
use crate::state::alert_feed::{alert_status, is_open_alert};
use crate::state::{Alert, AppState, CopItemKind, PolledFeed};
use crate::ui::{
    alert_status_badge_class, cop_sidebar_element_id, is_cop_item_selected, severity_badge_class, short_id,
};
use crate::workspace::dock_section::{section_status_memo, FeedNotice, UnreadableRecordsNotice};
use crate::workspace::section_status::SectionStatus;
use leptos::prelude::*;
use std::collections::{HashMap, VecDeque};
use web_sys::MouseEvent;

const STALE_AFTER_SECONDS: f64 = 60.0;
const LOST_AFTER_SECONDS: f64 = 300.0;

fn alert_severity(alert: &Alert) -> &str {
    alert.severity.as_deref().unwrap_or("normal")
}

fn alert_sort_rank(alert: &Alert) -> (u8, u8, i64) {
    let status_rank = match alert_status(alert) {
        // A failed action of the rule makes the alert no less urgent.
        _ if is_open_alert(alert) => 0,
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

#[component]
pub fn AlertsPane(active_filter: RwSignal<AlertFilter>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let alerts = state.alerts;
    let now_ms = ticking_now_ms();
    let rows = Memo::new(move |_| alerts.with(|alerts| alert_rows(alerts, active_filter.get())));
    let focus_after_handling = FocusAfterHandling::watching(rows);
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
                <label class="alert-filter">
                    <select
                        aria-label="Which alerts to show"
                        prop:value=move || active_filter.get().label()
                        on:change=move |event| {
                            let label = event_target_value(&event);
                            if let Some(filter) = AlertFilter::ALL.into_iter().find(|filter| filter.label() == label) {
                                active_filter.set(filter);
                            }
                        }
                    >
                        {AlertFilter::ALL.map(|filter| view! {
                            <option selected=move || active_filter.get() == filter>{filter.label()}</option>
                        }).collect_view()}
                    </select>
                </label>
                // The number of open alerts is in the heading of the section.
                {move || (critical_count() > 0).then(|| view! {
                    // Short, so that it stays beside the choice in the narrow dock of a small window.
                    <span class="tone-badge danger" title="Open alerts of critical or high severity">
                        {format!(
                            "{} {}critical or high",
                            critical_count(),
                            if active_filter.get() == AlertFilter::Open { "" } else { "open " },
                        )}
                    </span>
                })}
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
                        children=move |(row_key, alert)| view! { <AlertCard row_key alert rows focus_after_handling now_ms /> }
                    />
                </div>
            </Show>
        </div>
    }
}

/// The card stays while polls renew its alert, so the keyboard focus survives them;
/// only the text is rebuilt when the alert changed.
#[component]
fn AlertCard(
    row_key: String,
    alert: Alert,
    rows: Memo<Vec<(String, Alert)>>,
    focus_after_handling: FocusAfterHandling,
    now_ms: ReadSignal<f64>,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let selected_cop_item = state.selected_cop_item;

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

    let work = use_alert_work();
    let is_pending = work.is_status_change_pending(&alert_id);
    let status_change_problem = work.status_change_problem(&alert_id);
    let menu_alert_id = alert_id.clone();
    let change_status = move |change: StatusChange, event: MouseEvent| {
        if is_actionable.get_untracked() {
            focus_after_handling.expect_removal(&alert_id, change, &event);
            work.change_status(&state, &alert_id, change);
        }
    };
    let acknowledge = {
        let change_status = change_status.clone();
        move |event| change_status(StatusChange::Acknowledge, event)
    };
    let dismiss = move |event| change_status(StatusChange::Dismiss, event);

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
                        <span class="alert-card-destination">{move || record.with(|alert| alert_destination_text(alert).to_string())}</span>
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

            // Before the evidence: what can be done shows without scrolling.
            <div class="alert-card-actions">
                <button
                    class="btn-sm btn-ack"
                    data-status-change=StatusChange::Acknowledge.next_status()
                    disabled=move || !is_actionable.get()
                    // Not `disabled`, which would take the focus; a second press does nothing.
                    aria-disabled=move || is_pending.get().then_some("true")
                    on:click=acknowledge
                >
                    {move || if is_pending.get() { "Working" } else { "Acknowledge" }}
                </button>
                <button
                    class="btn-sm"
                    data-status-change=StatusChange::Dismiss.next_status()
                    disabled=move || !is_actionable.get()
                    aria-disabled=move || is_pending.get().then_some("true")
                    on:click=dismiss
                >
                    "Dismiss"
                </button>
                <AlertActionMenu alert_id=menu_alert_id now_ms />
            </div>

            // Of no use once the alert was handled, here or elsewhere.
            {move || status_change_problem.get().filter(|_| is_actionable.get()).map(|problem| view! {
                <div class="alert-card-error" role="alert">{problem}</div>
            })}

            {move || record.with(alert_card_evidence)}
        </article>
    }
}

/// What the alert says. Rebuilt only when the alert changed.
fn alert_card_text(alert: &Alert) -> impl IntoView + use<> {
    let message = alert_message(alert).unwrap_or_else(|| "No operator detail".to_string());
    let rule_outcome = rule_outcome_text(alert);
    view! {
        <p class="alert-card-message">{message}</p>
        {rule_outcome.map(|outcome| view! { <p class="alert-card-message alert-rule-outcome">{outcome}</p> })}
    }
}

/// What raised the alert and what of it can be played.
fn alert_card_evidence(alert: &Alert) -> impl IntoView + use<> {
    let payload_text = alert
        .payload
        .as_object()
        .filter(|fields| !fields.is_empty())
        .map(|_| alert.payload.to_string());

    view! {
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
    fn open_alerts_rank_by_severity_then_age_whatever_became_of_the_rules_action() {
        let ranked = |id, triggered_ns, status, severity: &str| Alert { severity: Some(severity.into()), ..alert(id, triggered_ns, status) };
        let alerts = VecDeque::from([
            ranked("handled", 9, "acknowledged", "critical"),
            ranked("new", 8, "sent", "normal"),
            ranked("newer-failed", 9, "action_failed", "normal"),
            ranked("critical-failed", 1, "action_failed", "critical"),
            ranked("high", 5, "sent", "high"),
        ]);
        let ids: Vec<String> = alert_rows(&alerts, AlertFilter::All).into_iter().map(|(_, alert)| alert.alert_id).collect();
        assert_eq!(ids, ["critical-failed", "high", "newer-failed", "new", "handled"]);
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

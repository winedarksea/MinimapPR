//! The chips with the state of the system, the same on the live map's ribbon and
//! on the strip of the other pages.

use super::connection::{connection_explanation, connection_text, connection_tone};
use super::detection_state::DetectionState;
use super::node_counts::NodeCounts;
use super::open_alerts::open_alert_count_memo;
use super::{missing_value_text, old_data_text, StatusTone};
use crate::api::TRACK_LIST_LIMIT;
use crate::panels::live_clock::ticking_now_ms;
use crate::state::feed_health::FeedAvailability;
use crate::state::{AppState, PolledFeed};
use leptos::prelude::*;

/// Where the count of open alerts leads: to the list on this page, or on the live map.
#[derive(Clone, Copy)]
pub enum OpenAlertsTarget {
    ListOnThisPage(Callback<()>),
    LiveMapPage { before_leaving: Callback<()> },
}

/// The age of a feed's data once the feed fails, else nothing.
fn feed_age_signal(state: &AppState, feed: PolledFeed, now_ms: ReadSignal<f64>) -> Signal<Option<String>> {
    let health = state.feed_health.of(feed);
    Signal::derive(move || health.with(|health| old_data_text(health, now_ms.get())))
}

#[component]
fn ChipContent(
    label: &'static str,
    value: Signal<String>,
    tone: Signal<StatusTone>,
    /// "40 s old"; the number is marked as old.
    #[prop(optional, into)]
    age: MaybeProp<String>,
) -> impl IntoView {
    view! {
        {move || tone.get().problem_icon().map(|icon| view! {
            <span class="material-symbols-rounded status-chip-icon" aria-hidden="true">{icon}</span>
        })}
        <span class="label">{label}</span>
        <span class="value">{move || value.get()}</span>
        {move || age.get().map(|age| view! { <span class="status-chip-age">{age}</span> })}
    }
}

fn chip_class(tone: StatusTone, is_old: bool) -> String {
    format!("strip-chip {}{}", tone.class(), if is_old { " status-chip-old" } else { "" })
}

#[component]
fn StatusChip(
    label: &'static str,
    #[prop(into)] value: Signal<String>,
    #[prop(into)] tone: Signal<StatusTone>,
    #[prop(optional, into)] age: MaybeProp<String>,
    #[prop(optional, into)] explanation: MaybeProp<String>,
    #[prop(optional_no_strip)] href: Option<&'static str>,
) -> impl IntoView {
    let class = move || chip_class(tone.get(), age.get().is_some());
    let title = move || explanation.get();
    match href {
        Some(href) => view! {
            <a href=href class=class title=title><ChipContent label value tone age /></a>
        }
        .into_any(),
        None => view! { <span class=class title=title><ChipContent label value tone age /></span> }.into_any(),
    }
}

/// One chip per kind of health that occurs, and always the number online.
#[component]
fn NodeChips(now_ms: ReadSignal<f64>, href: Option<&'static str>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let nodes = state.nodes;
    let counts = Memo::new(move |_| nodes.with(|nodes| NodeCounts::of(nodes)));
    let availability = state.feed_health.availability(PolledFeed::Nodes);
    let age = feed_age_signal(&state, PolledFeed::Nodes, now_ms);
    let has_loaded = move || !matches!(availability.get(), FeedAvailability::Loading | FeedAvailability::Failed { .. });

    let online_text = Signal::derive(move || {
        if has_loaded() { counts.get().online.to_string() } else { missing_value_text(&availability.get()).to_string() }
    });
    let online_tone = Signal::derive(move || match availability.get() {
        FeedAvailability::Loading => StatusTone::Neutral,
        FeedAvailability::Failed { .. } => StatusTone::Warning,
        FeedAvailability::Current => counts.get().online_tone(),
        FeedAvailability::Stale { .. } => counts.get().online_tone().when_old(),
    });
    let problems: [(&'static str, StatusTone, fn(NodeCounts) -> usize); 3] = [
        ("Offline", StatusTone::Danger, |counts| counts.offline),
        ("Degraded", StatusTone::Warning, |counts| counts.degraded),
        ("Health unknown", StatusTone::Warning, |counts| counts.unknown),
    ];
    view! {
        <StatusChip label="Online" value=online_text tone=online_tone age explanation="Nodes that report now" href />
        {problems
            .into_iter()
            .map(|(label, tone, count_of)| {
                let count = Memo::new(move |_| count_of(counts.get()));
                view! {
                    <Show when=move || { count.get() > 0 }>
                        <StatusChip label value=Signal::derive(move || count.get().to_string()) tone age href />
                    </Show>
                }
            })
            .collect_view()}
    }
}

#[component]
fn DetectionChip(now_ms: ReadSignal<f64>, href: Option<&'static str>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let fusion_status = state.fusion_status;
    let detection = Memo::new(move |_| fusion_status.with(|status| status.as_ref().map(DetectionState::of)));
    let availability = state.feed_health.availability(PolledFeed::FusionStatus);
    let age = feed_age_signal(&state, PolledFeed::FusionStatus, now_ms);
    let value = Signal::derive(move || match (detection.get(), availability.get()) {
        (Some(detection), _) => detection.text(),
        (None, FeedAvailability::Failed { .. }) => "Not known".to_string(),
        (None, _) => "Loading…".to_string(),
    });
    let tone = Signal::derive(move || match (detection.get(), availability.get()) {
        (Some(detection), FeedAvailability::Current) => detection.tone(),
        (Some(detection), _) => detection.tone().when_old(),
        (None, FeedAvailability::Failed { .. }) => StatusTone::Warning,
        (None, _) => StatusTone::Neutral,
    });
    view! {
        <StatusChip
            label="Detection"
            value
            tone
            age
            explanation="Whether the server turns what it hears into detections"
            href
        />
    }
}

#[component]
fn OpenAlertsChip(now_ms: ReadSignal<f64>, target: OpenAlertsTarget) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let count = open_alert_count_memo(&state);
    let list_availability = state.feed_health.availability(PolledFeed::Alerts);
    let list_age = feed_age_signal(&state, PolledFeed::Alerts, now_ms);
    let summary_age = feed_age_signal(&state, PolledFeed::CopStatus, now_ms);
    let age = Signal::derive(move || match count.with(|count| count.source) {
        PolledFeed::CopStatus => summary_age.get(),
        _ => list_age.get(),
    });
    let value = Signal::derive(move || {
        count
            .with(|count| count.total_text())
            .unwrap_or_else(|| missing_value_text(&list_availability.get()).to_string())
    });
    let tone = Signal::derive(move || match count.with(|count| count.total) {
        Some(0) => StatusTone::Neutral,
        Some(_) => StatusTone::Danger,
        None if matches!(list_availability.get(), FeedAvailability::Failed { .. }) => StatusTone::Warning,
        None => StatusTone::Neutral,
    });
    let class = move || chip_class(tone.get(), age.get().is_some());
    const TITLE: &str = "Show the open alerts";
    match target {
        OpenAlertsTarget::ListOnThisPage(show_list) => view! {
            <button type="button" class=class title=TITLE on:click=move |_| show_list.run(())>
                <ChipContent label="Open alerts" value tone age />
            </button>
        }
        .into_any(),
        OpenAlertsTarget::LiveMapPage { before_leaving } => view! {
            <a href="/cop" class=class title=TITLE on:click=move |_| before_leaving.run(())>
                <ChipContent label="Open alerts" value tone age />
            </a>
        }
        .into_any(),
    }
}

/// The number of the Tracks list.
#[component]
fn TracksChip(now_ms: ReadSignal<f64>, href: Option<&'static str>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let tracks = state.tracks;
    let availability = state.feed_health.availability(PolledFeed::Tracks);
    let age = feed_age_signal(&state, PolledFeed::Tracks, now_ms);
    let value = Signal::derive(move || {
        let count = tracks.with(Vec::len);
        match availability.get() {
            FeedAvailability::Loading | FeedAvailability::Failed { .. } if count == 0 => {
                missing_value_text(&availability.get()).to_string()
            }
            _ if count >= TRACK_LIST_LIMIT => format!("{count} or more"),
            _ => count.to_string(),
        }
    });
    let tone = Signal::derive(move || match availability.get() {
        FeedAvailability::Failed { .. } => StatusTone::Warning,
        _ => StatusTone::Neutral,
    });
    view! { <StatusChip label="Tracks" value tone age href /> }
}

/// Only while the summary fails: what it counts is shown from the lists.
#[component]
fn FailedSummaryChip(now_ms: ReadSignal<f64>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let availability = state.feed_health.availability(PolledFeed::CopStatus);
    let age = feed_age_signal(&state, PolledFeed::CopStatus, now_ms);
    move || {
        let (text, reason) = match availability.get() {
            FeedAvailability::Failed { reason } => ("Could not be loaded", reason),
            FeedAvailability::Stale { reason } => ("Not updating", reason),
            FeedAvailability::Loading | FeedAvailability::Current => return None,
        };
        Some(view! {
            <StatusChip label="Status summary" value=text.to_string() tone=StatusTone::Warning age explanation=reason />
        })
    }
}

#[component]
pub fn LiveStatusChips(open_alerts_target: OpenAlertsTarget) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let ws_status = state.ws_status;
    let now_ms = ticking_now_ms();
    // The live map shows the details beside the chips; other pages link to them.
    let link = |href: &'static str| match open_alerts_target {
        OpenAlertsTarget::ListOnThisPage(_) => None,
        OpenAlertsTarget::LiveMapPage { .. } => Some(href),
    };
    view! {
        <StatusChip
            label="Live events"
            value=Signal::derive(move || ws_status.with(connection_text).to_string())
            tone=Signal::derive(move || ws_status.with(connection_tone))
            explanation=Signal::derive(move || Some(ws_status.with(connection_explanation).to_string()))
        />
        <NodeChips now_ms href=link("/settings/nodes") />
        <DetectionChip now_ms href=link("/settings/server") />
        <OpenAlertsChip now_ms target=open_alerts_target />
        <TracksChip now_ms href=link("/cop") />
        <FailedSummaryChip now_ms />
    }
}

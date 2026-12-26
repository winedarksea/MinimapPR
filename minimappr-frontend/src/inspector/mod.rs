//! The selected item: a section at the foot of the right dock. It stays in place while
//! polls renew the record, and after the record has left the live lists.

mod parts;
mod place;
mod selected_alert;
mod selected_call;
mod selected_node;
mod selected_track;
mod selected_zone;
mod uncertainty_text;

use crate::audio::detection_actions::audio_analysis_href;
use crate::components::encoded_link::EncodedLink;
use crate::event_text::{id_score_text, location_evidence_text};
use crate::panels::live_row::row_record_memo;
use crate::state::{AppState, BirdEntity, CopItemKind, CopRecord, CopSelection, PolledFeed, SelectedCopItem};
use crate::ui::cop_sidebar_element_id;
use crate::workspace::dock_section::{section_status_memo, FeedNotice};
use leptos::prelude::*;
use parts::NameAndFacts;
use selected_alert::SelectedAlert;
use selected_call::SelectedCall;
use selected_node::SelectedNode;
use selected_track::SelectedTrack;
use selected_zone::SelectedZone;
use wasm_bindgen::JsCast;

fn feed_of(kind: CopItemKind) -> PolledFeed {
    match kind {
        CopItemKind::Track => PolledFeed::Tracks,
        CopItemKind::Detection => PolledFeed::Detections,
        CopItemKind::Alert => PolledFeed::Alerts,
        CopItemKind::Node => PolledFeed::Nodes,
        CopItemKind::Zone => PolledFeed::Zones,
        CopItemKind::Bird => PolledFeed::BirdEntities,
    }
}

/// The part of a row that takes the click; the row itself for the kinds without one.
fn row_control(selection: &CopSelection) -> Option<web_sys::HtmlElement> {
    let row = web_sys::window()?.document()?.get_element_by_id(&cop_sidebar_element_id(selection.kind, &selection.id))?;
    let control = row.query_selector("summary, .alert-card-select").ok().flatten().unwrap_or(row);
    control.dyn_into().ok()
}

/// The section takes room from the lists, which can push the chosen row out of view.
fn keep_selected_row_in_view(selection: CopSelection) {
    request_animation_frame(move || {
        if let Some(control) = row_control(&selection) {
            let nearest = web_sys::ScrollIntoViewOptions::new();
            nearest.set_block(web_sys::ScrollLogicalPosition::Nearest);
            control.scroll_into_view_with_scroll_into_view_options(&nearest);
        }
    });
}

#[component]
pub fn SelectedItemSection() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let selected_item = state.selected_item;
    // Rebuilt for another selection, or when its record arrives; not when it changes.
    let shown = Memo::new(move |_| {
        selected_item.with(|item| item.as_ref().map(|item| (item.selection.clone(), item.record.is_some())))
    });
    let selection = Memo::new(move |_| shown.with(|shown| shown.as_ref().map(|(selection, _)| selection.clone())));
    Effect::new(move |_| {
        if let Some(selection) = selection.get() {
            keep_selected_row_in_view(selection);
        }
    });

    move || {
        let (selection, _) = shown.get()?;
        let kind = selection.kind;
        let is_in_feed =
            Memo::new(move |_| selected_item.with(|item| item.as_ref().is_some_and(|item| item.is_in_feed)));
        let close = {
            let (state, selection) = (state.clone(), selection.clone());
            move |_| {
                state.clear_cop_selection();
                // The button is gone; without this the keyboard starts at the top again.
                if let Some(control) = row_control(&selection) {
                    let _ = control.focus();
                }
            }
        };
        Some(view! {
            <section class="selected-item" aria-label="Selected entity inspector">
                <header class="selected-item-header">
                    <span class="selected-item-kind">{format!("Selected {}", kind.as_label().to_lowercase())}</span>
                    <button type="button" class="topbar-iconbtn" title="Close inspector" on:click=close>
                        <span class="material-symbols-rounded" aria-hidden="true">"close"</span>
                    </button>
                </header>
                <div class="selected-item-body">
                    {update_notice(kind, is_in_feed, selected_item)}
                    {selected_record_view(selection, is_in_feed, selected_item)}
                </div>
            </section>
        })
    }
}

/// Why the shown record may be old.
fn update_notice(
    kind: CopItemKind,
    is_in_feed: Memo<bool>,
    selected_item: Memo<Option<SelectedCopItem>>,
) -> impl IntoView {
    let has_record =
        Memo::new(move |_| selected_item.with(|item| item.as_ref().is_some_and(|item| item.record.is_some())));
    let status = section_status_memo(Some(feed_of(kind)), Signal::derive(|| 1));
    move || match (is_in_feed.get(), has_record.get()) {
        (true, _) => view! { <FeedNotice feed=feed_of(kind) status /> }.into_any(),
        (false, true) => view! {
            <p class="feed-notice" role="note">
                {format!(
                    "No longer updating: this {} is no longer in the live feed. Its last known state is shown.",
                    kind.as_label().to_lowercase()
                )}
            </p>
        }
        .into_any(),
        (false, false) => ().into_any(),
    }
}

/// One view per kind of record. Each follows its record with a memo of its own.
fn selected_record_view(
    selection: CopSelection,
    is_in_feed: Memo<bool>,
    selected_item: Memo<Option<SelectedCopItem>>,
) -> AnyView {
    /// `$variant` of the selected record, renewed by every poll.
    macro_rules! record_memo {
        ($variant:ident, $first_copy:expr) => {
            row_record_memo($first_copy, move || {
                selected_item.with(|item| match item.as_ref()?.record.as_ref()? {
                    CopRecord::$variant(record) => Some(record.clone()),
                    _ => None,
                })
            })
        };
    }
    let first_copy = selected_item.with_untracked(|item| item.as_ref().and_then(|item| item.record.clone()));
    match first_copy {
        Some(CopRecord::Detection(call)) => {
            view! { <SelectedCall call=record_memo!(Detection, call) is_in_feed /> }.into_any()
        }
        Some(CopRecord::Track(track)) => view! { <SelectedTrack track=record_memo!(Track, track) /> }.into_any(),
        Some(CopRecord::Alert(alert)) => view! { <SelectedAlert alert=record_memo!(Alert, alert) /> }.into_any(),
        Some(CopRecord::Node(node)) => view! { <SelectedNode node=record_memo!(Node, node) /> }.into_any(),
        Some(CopRecord::Zone(zone)) => view! { <SelectedZone zone=record_memo!(Zone, zone) /> }.into_any(),
        // 1E: mount `selected_bird::SelectedBird` here, with `record_memo!(Bird, bird)`.
        Some(CopRecord::Bird(bird)) => view! { <SelectedBirdName bird=record_memo!(Bird, bird) /> }.into_any(),
        None => view! { <NotInTheLists selection /> }.into_any(),
    }
}

/// Nothing selects a bird yet; 1E replaces this with its own section.
#[component]
fn SelectedBirdName(bird: Memo<BirdEntity>) -> impl IntoView {
    view! {
        <NameAndFacts name=Signal::derive(move || bird.with(|bird| bird.species_top_label.clone()))>
            <span>{move || id_score_text(Some(bird.with(|bird| bird.species_top_probability)))}</span>
            <span>{move || location_evidence_text(bird.with(BirdEntity::location_evidence))}</span>
        </NameAndFacts>
    }
}

/// Selected from an alert that refers to something older than the lists.
#[component]
fn NotInTheLists(selection: CopSelection) -> impl IntoView {
    let kind = selection.kind.as_label().to_lowercase();
    let call_page = (selection.kind == CopItemKind::Detection).then(|| audio_analysis_href(&selection.id));
    view! {
        <p class="selected-item-message">{format!("This {kind} is not in the live lists, which hold the newest only.")}</p>
        <p class="selected-item-message"><code>{selection.id}</code></p>
        {call_page.map(|href| view! {
            <div class="selected-item-actions"><EncodedLink class="btn-sm" href>"Open this call"</EncodedLink></div>
        })}
    }
}

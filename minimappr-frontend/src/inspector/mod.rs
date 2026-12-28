//! The selected item: a section at the foot of the right dock. It stays in place while
//! polls renew the record, and after the record has left the live lists.

mod linked_call;
pub mod one_line;
mod page_links;
mod parts;
mod place;
mod selected_alert;
mod selected_bird;
mod selected_call;
mod selected_node;
mod selected_track;
mod selected_zone;
mod uncertainty_text;

use crate::audio::detection_actions::audio_analysis_href;
use crate::components::encoded_link::EncodedLink;
use crate::panels::live_row::row_record_memo;
use crate::state::selection::CallLookup;
use crate::state::{AppState, CopItemKind, CopRecord, CopSelection, PolledFeed, SelectedCopItem};
use crate::ui::cop_sidebar_element_id;
use crate::workspace::dock_section::{section_status_memo, FeedNotice};
use crate::workspace::live_map_panels::use_shown_live_map_panel;
use crate::workspace::registry::DrawerId;
use leptos::prelude::*;
use leptos::task::{spawn_local, tick};
use one_line::DetailsButton;
use page_links::ReviewLink;
use selected_alert::SelectedAlert;
use selected_bird::SelectedBird;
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

/// Where the focus goes when the selection is closed and its row is gone, filtered out or
/// in a closed section.
pub fn list_heading_selector(kind: CopItemKind) -> String {
    let section = match kind {
        CopItemKind::Track => DrawerId::Tracks,
        CopItemKind::Detection => DrawerId::Detections,
        CopItemKind::Alert => DrawerId::Alerts,
        CopItemKind::Node => DrawerId::Nodes,
        CopItemKind::Zone => DrawerId::Zones,
        CopItemKind::Bird => return ".heard-nearby-header".to_string(),
    };
    format!(".workspace-drawer[aria-label='{}'] .workspace-drawer-header", section.title())
}

/// A bird drawn on the map has no row, but a label that takes the focus.
fn map_label_selector(selection: &CopSelection) -> Option<String> {
    let quoted_id = selection.id.replace('\\', "\\\\").replace('"', "\\\"");
    (selection.kind == CopItemKind::Bird).then(|| format!(".map-bird-label[data-entity-id=\"{quoted_id}\"]"))
}

/// Without this the keyboard starts at the top of the page again.
pub fn return_focus_from(selection: &CopSelection) {
    let Some(document) = web_sys::window().and_then(|window| window.document()) else { return };
    let find = |selector: String| {
        document.query_selector(&selector).ok().flatten()?.dyn_into::<web_sys::HtmlElement>().ok()
    };
    let candidates = [
        row_control(selection),
        map_label_selector(selection).and_then(find),
        find(list_heading_selector(selection.kind)),
    ];
    for candidate in candidates.into_iter().flatten() {
        if takes_focus(&candidate) {
            return;
        }
    }
}

/// One that is not displayed, or no longer in the page, does not take it.
pub fn takes_focus(element: &web_sys::HtmlElement) -> bool {
    let _ = element.focus();
    document().active_element().as_ref() == Some(element.as_ref())
}

/// The section takes room from the lists, which can push the chosen row out of view.
/// Done as soon as the section is in the page, not in the next frame: on a slow screen
/// the list may have been scrolled elsewhere by then, and would jump back.
fn keep_selected_row_in_view(selection: CopSelection) {
    spawn_local(async move {
        tick().await;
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
    let one_line = use_shown_live_map_panel().selected_item_one_line;
    // Rebuilt for another selection, or when its record arrives; not when it changes.
    let shown = Memo::new(move |_| {
        selected_item.with(|item| item.as_ref().map(|item| (item.selection.clone(), item.record.is_some())))
    });
    let selection = Memo::new(move |_| shown.with(|shown| shown.as_ref().map(|(selection, _)| selection.clone())));
    let body = NodeRef::<leptos::html::Div>::new();
    Effect::new(move |_| {
        if let Some(selection) = selection.get() {
            keep_selected_row_in_view(selection);
            // The same element shows the next item: that one begins with its name.
            if let Some(body) = body.get_untracked() {
                body.set_scroll_top(0);
            }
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
                return_focus_from(&selection);
            }
        };
        Some(view! {
            <section
                class="selected-item"
                class:is-one-line=move || one_line.get()
                aria-label="Selected entity inspector"
            >
                <header class="selected-item-header">
                    <span class="selected-item-kind">{format!("Selected {}", kind.as_label().to_lowercase())}</span>
                    {not_updating_mark(kind, is_in_feed, selected_item)}
                    <DetailsButton one_line />
                    <button type="button" class="topbar-iconbtn" title="Close inspector" on:click=close>
                        <span class="material-symbols-rounded" aria-hidden="true">"close"</span>
                    </button>
                </header>
                <div class="selected-item-body" node_ref=body>
                    {update_notice(kind, is_in_feed, selected_item)}
                    {selected_record_view(selection, selected_item)}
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

/// Stands for `update_notice` while the item is one line.
fn not_updating_mark(
    kind: CopItemKind,
    is_in_feed: Memo<bool>,
    selected_item: Memo<Option<SelectedCopItem>>,
) -> impl IntoView {
    let status = section_status_memo(Some(feed_of(kind)), Signal::derive(|| 1));
    let is_shown = Memo::new(move |_| {
        if is_in_feed.get() {
            status.with(|status| status.notice_text(None).is_some())
        } else {
            selected_item.with(|item| item.as_ref().is_some_and(|item| item.record.is_some()))
        }
    });
    move || is_shown.get().then(|| view! {
        <span class="selected-item-not-updating" role="img" aria-label="Not updating" title="Not updating">
            <span class="material-symbols-rounded" aria-hidden="true">"sync_problem"</span>
        </span>
    })
}

/// One view per kind of record. Each follows its record with a memo of its own.
fn selected_record_view(
    selection: CopSelection,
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
            view! { <SelectedCall call=record_memo!(Detection, call) /> }.into_any()
        }
        Some(CopRecord::Track(track)) => view! { <SelectedTrack track=record_memo!(Track, track) /> }.into_any(),
        Some(CopRecord::Alert(alert)) => view! { <SelectedAlert alert=record_memo!(Alert, alert) /> }.into_any(),
        Some(CopRecord::Node(node)) => view! { <SelectedNode node=record_memo!(Node, node) /> }.into_any(),
        Some(CopRecord::Zone(zone)) => view! { <SelectedZone zone=record_memo!(Zone, zone) /> }.into_any(),
        Some(CopRecord::Bird(bird)) => view! { <SelectedBird bird=record_memo!(Bird, bird) /> }.into_any(),
        None => view! { <NotInTheLists selection /> }.into_any(),
    }
}

/// Selected from an alert or an address that refers to something older than the lists.
#[component]
fn NotInTheLists(selection: CopSelection) -> impl IntoView {
    let call_from_address = use_context::<AppState>().expect("AppState").call_from_address;
    let (kind_is_call, selected_id) = (selection.kind == CopItemKind::Detection, selection.id.clone());
    let lookup = Memo::new(move |_| {
        call_from_address.with(|call| {
            call.as_ref().filter(|call| kind_is_call && call.id == selected_id).map(|call| call.lookup.clone())
        })
    });
    let ask_again = move |_| {
        call_from_address.update(|call| {
            if let Some(call) = call {
                call.try_again();
            }
        });
    };
    let selection = StoredValue::new(selection);
    move || match lookup.get() {
        Some(CallLookup::Loading) => view! { <p class="selected-item-message">"Loading this call…"</p> }.into_any(),
        Some(CallLookup::Gone) => view! {
            <p class="selected-item-message">"This call is no longer stored, so there is nothing to play or review."</p>
            <p class="selected-item-message"><code>{selection.with_value(|selection| selection.id.clone())}</code></p>
        }
        .into_any(),
        Some(CallLookup::Failed { reason }) => view! {
            <p class="selected-item-message" role="alert">{format!("This call could not be loaded: {reason}")}</p>
            <button type="button" class="btn-sm" on:click=ask_again>"Try again"</button>
            <NotInTheLiveLists selection=selection.get_value() />
        }
        .into_any(),
        Some(CallLookup::Found(_)) | None => {
            view! { <NotInTheLiveLists selection=selection.get_value() /> }.into_any()
        }
    }
}

#[component]
fn NotInTheLiveLists(selection: CopSelection) -> impl IntoView {
    let kind = selection.kind.as_label().to_lowercase();
    let call_id = (selection.kind == CopItemKind::Detection).then(|| selection.id.clone());
    view! {
        <p class="selected-item-message stays-in-one-line">{format!("This {kind} is not in the live lists, which hold the newest only.")}</p>
        <p class="selected-item-message"><code>{selection.id}</code></p>
        {call_id.map(|call_id| view! {
            <div class="selected-item-actions">
                <EncodedLink class="btn-sm" href=audio_analysis_href(&call_id)>"Open this call"</EncodedLink>
                <ReviewLink call_id />
            </div>
        })}
    }
}

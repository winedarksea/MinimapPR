//! What the rows of the live lists share: one expandable row per record, open
//! exactly while its record is the selected item, highlighted on hover and focus.

use crate::map::bindings::pan_to;
use crate::state::{AppState, CopItemKind};
use crate::ui::{cop_sidebar_element_id, is_cop_item_selected};
use crate::workspace::live_map_panels::{use_shown_live_map_panel, LiveMapPanel};
use leptos::ev::MouseEvent;
use leptos::prelude::*;

/// The newest copy of a row's record. A row outlives its record by a moment, so
/// the last copy is kept.
pub fn row_record_memo<T>(first_copy: T, find: impl Fn() -> Option<T> + Send + Sync + 'static) -> Memo<T>
where
    T: Clone + PartialEq + Send + Sync + 'static,
{
    Memo::new(move |previous: Option<&T>| {
        find().or_else(|| previous.cloned()).unwrap_or_else(|| first_copy.clone())
    })
}

/// A removed row sends no leave or blur event, and its highlight would stay for good.
pub fn end_cop_hover_with_the_row(state: &AppState, kind: CopItemKind, id: &str) {
    let state = state.clone();
    let id = id.to_string();
    on_cleanup(move || {
        state.end_cop_hover(kind, id.clone());
        state.end_cop_focus(kind, id.clone());
    });
}

/// For `mousemove`, not `mouseenter`: that one also fires when the list shifts under a
/// resting pointer, as it does when the selected item opens, and would then highlight
/// a row nobody pointed at.
pub fn begin_cop_hover_while_moving(state: &AppState, kind: CopItemKind, id: &str) {
    let is_hovered = state.hovered_cop_item.with_untracked(|hovered| is_cop_item_selected(hovered, kind, id));
    if !is_hovered {
        state.begin_cop_hover(kind, id);
    }
}

/// `summary` is always shown, `body` only while the row is open: its actions, since
/// the selected-item section shows the details at the same time. A click selects
/// the record and shows `map_anchor` on the map; on an open row it closes it.
#[component]
pub fn LiveRow(
    kind: CopItemKind,
    id: String,
    #[prop(into)] is_dimmed: Signal<bool>,
    #[prop(into)] map_anchor: Signal<Option<(f64, f64)>>,
    #[prop(into)] summary: ViewFn,
    #[prop(into)] body: ViewFn,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let selected_cop_item = state.selected_cop_item;
    let element_id = cop_sidebar_element_id(kind, &id);
    end_cop_hover_with_the_row(&state, kind, &id);

    let selected_id = id.clone();
    let is_open = Memo::new(move |_| {
        selected_cop_item.with(|selection| is_cop_item_selected(selection, kind, &selected_id))
    });
    let begin_hover = {
        let (state, id) = (state.clone(), id.clone());
        move || begin_cop_hover_while_moving(&state, kind, &id)
    };
    let end_hover = {
        let (state, id) = (state.clone(), id.clone());
        move || state.end_cop_hover(kind, id.clone())
    };
    let begin_focus = {
        let (state, id) = (state.clone(), id.clone());
        move || state.begin_cop_focus(kind, id.clone())
    };
    let end_focus = {
        let (state, id) = (state.clone(), id.clone());
        move || state.end_cop_focus(kind, id.clone())
    };
    let toggle_selection = move |event: MouseEvent| {
        // The selection opens and closes the row, not the browser.
        event.prevent_default();
        if is_open.get_untracked() {
            state.clear_cop_selection();
            return;
        }
        state.select_cop_item(kind, id.clone());
        if let Some((lat, lon)) = map_anchor.get_untracked() {
            pan_to(lat, lon);
        }
    };

    view! {
        <li>
            <details
                id=element_id
                class="compact-row"
                class:cop-row-selected=move || is_open.get()
                class:track-row-stale=move || is_dimmed.get()
                open=move || is_open.get()
                on:mousemove=move |_| begin_hover()
                on:mouseleave=move |_| end_hover()
                on:focusin=move |_| begin_focus()
                on:focusout=move |_| end_focus()
            >
                <summary class="live-row-summary" on:click=toggle_selection>
                    {summary.run()}
                </summary>
                {move || is_open.get().then(|| body.run())}
            </details>
        </li>
    }
}

#[component]
pub fn CenterOnMapButton(#[prop(into)] map_anchor: Signal<Option<(f64, f64)>>, title: &'static str) -> impl IntoView {
    let shown_panel = use_shown_live_map_panel();
    move || {
        map_anchor.get().map(|(lat, lon)| view! {
            <button
                class="btn-sm"
                title=title
                on:click=move |_| {
                    shown_panel.show(LiveMapPanel::Map);
                    pan_to(lat, lon);
                }
            >
                "Show on map"
            </button>
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_follows_its_record_and_keeps_the_last_copy() {
        Owner::new().with(|| {
            let feed = RwSignal::new(vec![("a", 1), ("b", 1)]);
            let record = row_record_memo(("b", 1), move || {
                feed.with(|items| items.iter().find(|item| item.0 == "b").copied())
            });
            feed.set(vec![("c", 7), ("b", 2)]);
            assert_eq!(record.get_untracked(), ("b", 2));
            feed.set(vec![("c", 7)]);
            assert_eq!(record.get_untracked(), ("b", 2));
        });
    }
}

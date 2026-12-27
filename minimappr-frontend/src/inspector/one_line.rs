//! On a phone the details of the selected item cover half of a list. In a list that was opened for
//! something else they are one line, until a tap; the styles are in `phone-live-map.css`. Wider
//! windows have room for both and ignore this.

use crate::state::CopSelection;
use leptos::prelude::*;

#[derive(Clone, Copy)]
pub struct SelectedItemOneLine(RwSignal<bool>);

impl SelectedItemOneLine {
    /// Belongs to the app: links on other pages choose a panel too.
    pub fn new(selected: RwSignal<Option<CopSelection>>) -> Self {
        let is_one_line = RwSignal::new(false);
        // Also when the same item is chosen again: its details are asked for.
        Effect::new(move |_| {
            selected.track();
            is_one_line.set(false);
        });
        Self(is_one_line)
    }

    pub fn get(self) -> bool {
        self.0.get()
    }

    pub fn set(self, is_one_line: bool) {
        self.0.set(is_one_line);
    }
}

/// Only phones show it, and only in the lists where the item can be one line.
#[component]
pub fn DetailsButton(one_line: SelectedItemOneLine) -> impl IntoView {
    view! {
        <button
            type="button"
            class="topbar-iconbtn selected-item-details"
            aria-label="Details"
            aria-expanded=move || (!one_line.get()).to_string()
            on:click=move |_| one_line.0.update(|is_one_line| *is_one_line = !*is_one_line)
        >
            <span class="material-symbols-rounded" aria-hidden="true">
                {move || if one_line.get() { "expand_less" } else { "expand_more" }}
            </span>
        </button>
    }
}

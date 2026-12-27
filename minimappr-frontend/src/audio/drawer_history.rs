//! Browser Back closes the drawer, as it closes whatever else fills a phone's screen. For that an
//! open drawer has a history entry of its own, with the address of the page below it.

use leptos::ev;
use leptos::prelude::*;
use leptos_router::hooks::use_location;
use wasm_bindgen::JsValue;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Entry {
    #[default]
    None,
    Current,
    /// Going back from it was asked for, and has not happened yet.
    Leaving,
}

pub fn close_with_browser_back(is_open: RwSignal<bool>) {
    let entry = StoredValue::new(Entry::default());
    let add_entry = move || {
        let address = window().location().href().unwrap_or_default();
        if window_history().push_state_with_url(&JsValue::NULL, "", Some(&address)).is_ok() {
            entry.set_value(Entry::Current);
        }
    };

    // Another page has entries of its own: Expand has replaced this one (`replace` on its link).
    let pathname = use_location().pathname;
    Effect::new(move |previous: Option<String>| {
        let current = pathname.get();
        if previous.is_some_and(|previous| previous != current) {
            entry.set_value(Entry::None);
        }
        current
    });

    Effect::new(move |_| match (is_open.get(), entry.get_value()) {
        (true, Entry::None) => add_entry(),
        (false, Entry::Current) => {
            entry.set_value(Entry::Leaving);
            let _ = window_history().back();
        }
        // Opened again before the last entry was left: `popstate` below adds the next one.
        _ => {}
    });

    let listener = window_event_listener(ev::popstate, move |_| match entry.get_value() {
        Entry::Current => {
            entry.set_value(Entry::None);
            is_open.set(false);
        }
        Entry::Leaving => {
            entry.set_value(Entry::None);
            if is_open.get_untracked() {
                add_entry();
            }
        }
        Entry::None => {}
    });
    on_cleanup(move || listener.remove());
}

fn window_history() -> web_sys::History {
    window().history().expect("a window has a history")
}

//! Keeps the keyboard focus in a list whose rows change order.

use leptos::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{FocusOptions, HtmlElement};

/// `None` when the focus is on the page itself, so on nothing.
pub fn focused_element() -> Option<HtmlElement> {
    let document = web_sys::window()?.document()?;
    let focused = document.active_element()?.dyn_into::<HtmlElement>().ok()?;
    let is_page_itself = document.body().is_some_and(|body| body == focused);
    (!is_page_itself).then_some(focused)
}

/// Call it in the `each` of a keyed `For`, which runs just before the rows are put
/// in their new order. The browser takes the focus from an element that is moved;
/// this gives it back right after, without scrolling to it.
pub fn keep_focus_while_rows_move() {
    let Some(focused) = focused_element() else {
        return;
    };
    queue_microtask(move || {
        if focused_element().is_none() && focused.is_connected() {
            let without_scrolling = FocusOptions::new();
            without_scrolling.set_prevent_scroll(true);
            let _ = focused.focus_with_options(&without_scrolling);
        }
    });
}

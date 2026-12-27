//! Returns the focus to where the drawer was opened. Closing it removes the focused element, and
//! the keyboard would start at the top of the page again.

use crate::inspector::{return_focus_from, takes_focus};
use crate::state::CopSelection;
use leptos::prelude::*;
use leptos::task::{spawn_local, tick};
use wasm_bindgen::JsCast;
use web_sys::HtmlElement;

#[derive(Clone, Copy)]
pub struct DrawerFocus(StoredValue<Option<HtmlElement>, LocalStorage>);

/// The focused element; `None` when nothing has the focus, which is then said to be on the body.
fn focused_element() -> Option<HtmlElement> {
    let element = document().active_element()?.dyn_into::<HtmlElement>().ok()?;
    (Some(&element) != document().body().as_ref()).then_some(element)
}

impl DrawerFocus {
    /// `shown_item`: what the drawer shows. Its row gets the focus when the button is gone.
    pub fn return_when_closed(is_open: RwSignal<bool>, shown_item: Signal<Option<CopSelection>>) -> Self {
        let opener = StoredValue::new_local(None::<HtmlElement>);
        Effect::new(move |was_open: Option<bool>| {
            let is_open = is_open.get();
            if was_open == Some(true) && !is_open {
                let opener = opener.try_update_value(Option::take).flatten();
                let item = shown_item.get_untracked();
                spawn_local(async move {
                    tick().await; // The drawer is out of the page.
                    // Somebody who closed it by choosing a panel has the focus there.
                    if focused_element().is_some() || opener.is_some_and(|opener| takes_focus(&opener)) {
                        return;
                    }
                    if let Some(item) = item {
                        return_focus_from(&item);
                    }
                });
            }
            is_open
        });
        Self(opener)
    }

    pub fn move_into(self, panel: &HtmlElement) {
        // Another call shown in the open drawer keeps the first button.
        self.0.update_value(|opener| *opener = opener.take().or_else(focused_element));
        let _ = panel.focus();
    }
}

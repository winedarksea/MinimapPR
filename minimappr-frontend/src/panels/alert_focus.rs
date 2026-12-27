//! Handling an alert with the keyboard takes its card out of the list, and the focus with it.
//! The focus goes on to the next alert, so that a list can be worked through without a pointer.

use crate::inspector::list_heading_selector;
use crate::panels::alert_actions::StatusChange;
use crate::panels::row_focus::focused_element;
use crate::state::alert_feed::is_open_alert;
use crate::state::{Alert, CopItemKind};
use crate::ui::cop_sidebar_element_id;
use leptos::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{HtmlElement, MouseEvent};

#[derive(Clone, Copy)]
pub struct FocusAfterHandling {
    /// The alert whose button was pressed, and that button.
    expected: StoredValue<Option<(String, StatusChange)>>,
}

impl FocusAfterHandling {
    /// `rows` are those of the list, in order.
    pub fn watching(rows: Memo<Vec<(String, Alert)>>) -> Self {
        let expected = StoredValue::new(None::<(String, StatusChange)>);
        let open_ids = Memo::new(move |_| {
            rows.with(|rows| {
                rows.iter().filter(|(_, alert)| is_open_alert(alert)).map(|(_, alert)| alert.alert_id.clone()).collect::<Vec<_>>()
            })
        });
        Effect::new(move |previous_ids: Option<Vec<String>>| {
            let ids = open_ids.get();
            let handled = expected.with_value(|expected| {
                expected.clone().filter(|(alert_id, _)| !ids.contains(alert_id))
            });
            if let Some((handled_id, change)) = handled {
                expected.set_value(None);
                let next_id = next_open_id(&previous_ids.unwrap_or_default(), &ids, &handled_id);
                // By the next frame the list shows its new rows.
                request_animation_frame(move || move_focus(next_id, change));
            }
            ids
        });
        Self { expected }
    }

    /// Only for a press by keyboard: a pointer does not need the focus, which would mark another alert.
    pub fn expect_removal(self, alert_id: &str, change: StatusChange, press: &MouseEvent) {
        let is_from_keyboard = press.detail() == 0;
        self.expected.set_value(is_from_keyboard.then(|| (alert_id.to_string(), change)));
    }
}

/// The open alert below the handled one, or else the one above it.
fn next_open_id(previous_ids: &[String], ids: &[String], handled_id: &str) -> Option<String> {
    let place = previous_ids.iter().position(|id| id == handled_id)?;
    let (above, below) = previous_ids.split_at(place);
    below.iter().chain(above.iter().rev()).find(|id| ids.contains(id)).cloned()
}

fn move_focus(next_id: Option<String>, change: StatusChange) {
    // The person may be elsewhere by now. A handled alert that is still listed has disabled buttons.
    if focused_element().is_some_and(|focused| !focused.has_attribute("disabled")) {
        return;
    }
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let same_button = next_id.and_then(|alert_id| {
        let card = document.get_element_by_id(&cop_sidebar_element_id(CopItemKind::Alert, &alert_id))?;
        card.query_selector(&format!("[data-status-change={}]", change.next_status())).ok().flatten()
    });
    let target = same_button
        .or_else(|| document.query_selector(&list_heading_selector(CopItemKind::Alert)).ok().flatten())
        .and_then(|element| element.dyn_into::<HtmlElement>().ok());
    if let Some(target) = target {
        let _ = target.focus();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_focus_goes_down_the_list_and_up_from_its_end() {
        let ids = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<Vec<_>>();
        let next = |now: &[&str], handled: &str| next_open_id(&ids(&["a", "b", "c"]), &ids(now), handled);
        assert_eq!(next(&["a", "c"], "b").as_deref(), Some("c"));
        assert_eq!(next(&["a", "b"], "c").as_deref(), Some("b"));
        assert_eq!(next(&["new", "a"], "b").as_deref(), Some("a"), "the next one is gone too");
        assert_eq!(next(&[], "b"), None);
    }
}

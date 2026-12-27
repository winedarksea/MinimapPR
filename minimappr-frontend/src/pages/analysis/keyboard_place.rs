//! Where the keyboard goes on after a followed link: at the heading of the page
//! it opened, and, back again, at the link. The browser would start at the top.

use crate::panels::row_focus::focused_element;
use gloo_timers::future::TimeoutFuture;
use leptos::html::ElementType;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;
use wasm_bindgen::JsCast;
use web_sys::{HtmlElement, HtmlHeadingElement};

const IN_DOCUMENT_CHECK_INTERVAL_MS: u32 = 16;

/// The link last followed on each page, by the page's path. Empty when the
/// address was opened directly: then nobody's place was lost.
#[derive(Clone, Copy)]
pub struct FollowedLinks(StoredValue<HashMap<String, String>>);

impl FollowedLinks {
    pub fn new() -> Self {
        Self(StoredValue::new(HashMap::new()))
    }

    pub fn remember(self, page_path: String, address: String) {
        let opened_path = address.split('?').next().unwrap_or_default().to_string();
        self.0.update_value(|links| {
            // Opened anew, that page starts at its heading.
            links.remove(&opened_path);
            links.insert(page_path, address);
        });
    }

    fn link_in(self, page_path: &str, part: &web_sys::Element) -> Option<HtmlElement> {
        let address = self.0.try_with_value(|links| links.get(page_path).cloned()).flatten()?;
        // Addresses are percent-encoded, so without a quotation mark.
        part.query_selector(&format!("a[href=\"{address}\"]")).ok()??.dyn_into().ok()
    }

    fn forget(self, page_path: &str) {
        self.0.update_value(|links| {
            links.remove(page_path);
        });
    }

    fn is_empty(self) -> bool {
        self.0.with_value(HashMap::is_empty)
    }

    /// For the heading of a page that links lead to; it needs `tabindex="-1"`.
    pub fn focus_heading_when_shown(self, heading: NodeRef<leptos::html::H2>) {
        Effect::new(move |_| {
            let Some(heading) = heading.get().filter(|_| !self.is_empty()) else { return };
            focus_when_shown(heading.into());
        });
    }

    /// For each part of a page that holds links, also one that comes with the answer.
    /// A link whose address has changed since is not found.
    pub fn focus_followed_link_when_shown<E>(self, page_path: String, part: NodeRef<E>)
    where
        E: ElementType + 'static,
        E::Output: AsRef<web_sys::Element> + JsCast + Clone + 'static,
    {
        Effect::new(move |_| {
            let Some(part) = part.get() else { return };
            if let Some(link) = self.link_in(&page_path, part.as_ref()) {
                self.forget(&page_path);
                focus_when_shown(link);
            }
        });
    }
}

/// Not when a person has put the focus somewhere. On a heading it was put by us,
/// and the followed link may come later than that.
fn focus_when_shown(element: HtmlElement) {
    let while_page_is_open = StoredValue::new(()); // Goes with the page.
    spawn_local(async move {
        if wait_until_in_document(&element, || while_page_is_open.try_get_value().is_none()).await && !is_focus_placed_by_a_person() {
            let _ = element.focus();
        }
    });
}

fn is_focus_placed_by_a_person() -> bool {
    focused_element().is_some_and(|focused| !focused.has_type::<HtmlHeadingElement>())
}

/// A page opened from another one is built before it is in the document. False when it was left first.
pub async fn wait_until_in_document(element: &web_sys::Element, is_page_left: impl Fn() -> bool) -> bool {
    while !element.is_connected() {
        TimeoutFuture::new(IN_DOCUMENT_CHECK_INTERVAL_MS).await;
        if is_page_left() {
            return false;
        }
    }
    true
}

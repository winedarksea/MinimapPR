//! Where the keyboard goes on after a followed link: at the heading of the page
//! it opened, and, back again, at the link. The browser would start at the top.

use crate::panels::row_focus::focused_element;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;
use wasm_bindgen::JsCast;
use web_sys::HtmlElement;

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
        self.0.update_value(|links| {
            links.insert(page_path, address);
        });
    }

    fn take(self, page_path: &str) -> Option<String> {
        self.0.try_update_value(|links| links.remove(page_path)).flatten()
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

    /// For the part of a page that holds its links. A link whose address has changed since is left alone.
    pub fn focus_followed_link_when_shown(self, page_path: String, links: NodeRef<leptos::html::Div>) {
        Effect::new(move |_| {
            let Some(links) = links.get() else { return };
            // Addresses are percent-encoded, so without a quotation mark.
            let link = self.take(&page_path).and_then(|address| links.query_selector(&format!("a[href=\"{address}\"]")).ok()?);
            if let Some(link) = link.and_then(|link| link.dyn_into::<HtmlElement>().ok()) {
                focus_when_shown(link);
            }
        });
    }
}

/// Not when the focus is on something: a person has put it there.
fn focus_when_shown(element: HtmlElement) {
    let while_page_is_open = StoredValue::new(()); // Goes with the page.
    spawn_local(async move {
        if wait_until_in_document(&element, || while_page_is_open.try_get_value().is_none()).await && focused_element().is_none() {
            let _ = element.focus();
        }
    });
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

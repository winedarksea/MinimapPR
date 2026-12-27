//! A link inside the app whose path holds an encoded id.

use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use web_sys::MouseEvent;

const MAIN_BUTTON: i16 = 0;

/// `href` must be encoded already.
///
/// The router's own handling of `<a>` clicks decodes the path once before it shows it,
/// so an id with a "%" ends in an address that no longer loads. `navigate` does not.
#[component]
pub fn EncodedLink(
    #[prop(into)] href: String,
    #[prop(optional)] class: &'static str,
    #[prop(optional, into)] title: Option<&'static str>,
    children: Children,
) -> impl IntoView {
    let navigate = use_navigate();
    let address = href.clone();
    let open_in_app = move |event: MouseEvent| {
        let opens_elsewhere = event.ctrl_key() || event.meta_key() || event.shift_key() || event.alt_key();
        if event.button() != MAIN_BUTTON || opens_elsewhere {
            return;
        }
        event.prevent_default();
        navigate(&address, Default::default());
    };
    view! { <a class=class title=title href=href on:click=open_in_app>{children()}</a> }
}

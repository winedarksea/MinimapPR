//! Writing an address of the app's own accord, without harm to the browser's Back.

use leptos::prelude::*;
use leptos_router::hooks::{use_location, use_navigate};
use leptos_router::NavigateOptions;

/// Whether a page that corrects its own address may replace it. The router shows a
/// followed link's page before it puts its address in the bar. Until then the bar
/// holds the page the link is on, and replacing that would lose it from the history.
pub fn is_in_the_address_bar(path: &str, raw_query: &str) -> bool {
    let bar = window().location();
    bar.pathname().is_ok_and(|shown| shown == path)
        && bar.search().is_ok_and(|shown| shown.trim_start_matches('?') == raw_query.trim_start_matches('?'))
}

/// Leads on to `path`. Opened directly, the address that leads on is replaced:
/// left in the history, it would catch Back.
#[component]
pub fn RedirectOutOfHistory(path: &'static str) -> impl IntoView {
    let location = use_location();
    let replace = is_in_the_address_bar(&location.pathname.get_untracked(), &location.search.get_untracked());
    use_navigate()(path, NavigateOptions { replace, ..Default::default() });
}

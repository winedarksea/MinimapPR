//! "Loading…", and after a while why it takes so long.

use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;

const SLOW_AFTER_MS: u32 = 10_000;
const LONG_PERIOD_TEXT: &str = " A long period can take a while. You can choose another one meanwhile.";

/// `slow_text` for a page whose period is always short.
#[component]
pub fn LoadingNotice(#[prop(default = LONG_PERIOD_TEXT)] slow_text: &'static str) -> impl IntoView {
    let is_slow = RwSignal::new(false);
    spawn_local(async move {
        TimeoutFuture::new(SLOW_AFTER_MS).await;
        let _ = is_slow.try_set(true); // Nothing when the answer came first.
    });
    view! {
        <span role="status">"Loading…" {move || is_slow.get().then_some(slow_text)}</span>
    }
}

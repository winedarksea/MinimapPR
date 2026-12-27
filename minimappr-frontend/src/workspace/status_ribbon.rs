use crate::live_status::chips::{LiveStatusChips, OpenAlertsTarget};
use leptos::prelude::*;

#[component]
pub fn StatusRibbon(show_open_alerts: Callback<()>) -> impl IntoView {
    view! {
        <section class="workspace-status-ribbon live-status" aria-label="Live system status">
            <LiveStatusChips open_alerts_target=OpenAlertsTarget::ListOnThisPage(show_open_alerts) />
        </section>
    }
}

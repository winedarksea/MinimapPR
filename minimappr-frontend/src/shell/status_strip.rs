use crate::live_status::chips::{LiveStatusChips, OpenAlertsTarget};
use crate::workspace::live_map_panels::{use_shown_live_map_panel, LiveMapPanel};
use crate::workspace::layout::WorkspaceLayout;
use leptos::prelude::*;
use leptos_router::hooks::use_location;

/// The number of open alerts leads to their list, also when that was closed by hand.
fn open_alert_section_on_live_map() {
    WorkspaceLayout { alerts_open: true, ..WorkspaceLayout::load() }.save();
}

/// Below the top bar of every page but the live map, which has its own ribbon.
#[component]
pub fn StatusStrip() -> impl IntoView {
    let location = use_location();
    let is_live_map = Memo::new(move |_| location.pathname.with(|path| path.starts_with("/cop")));
    let shown_panel = use_shown_live_map_panel();
    let before_leaving = Callback::new(move |()| {
        open_alert_section_on_live_map();
        shown_panel.show(LiveMapPanel::Alerts);
    });
    view! {
        <Show when=move || !is_live_map.get()>
            <section class="system-strip live-status" aria-label="System status">
                <LiveStatusChips open_alerts_target=OpenAlertsTarget::LiveMapPage { before_leaving } />
            </section>
        </Show>
    }
}

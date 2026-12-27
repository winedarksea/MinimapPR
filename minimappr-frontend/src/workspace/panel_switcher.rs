//! The bar at the bottom of a phone that chooses the panel of the live map page. Outside the page,
//! below the strips with Stop, so that neither covers the other. Wider windows hide it.

use super::warnings_out_of_view::use_warnings_out_of_view;
use super::live_map_panels::{choose_live_map_panel, use_shown_live_map_panel, LiveMapPanel};
use crate::live_status::open_alerts::open_alert_count_memo;
use crate::state::AppState;
use leptos::prelude::*;
use leptos_router::hooks::use_location;

/// Mounted once, inside the router.
#[component]
pub fn PanelSwitcher() -> impl IntoView {
    let pathname = use_location().pathname;
    let is_live_map = Memo::new(move |_| pathname.with(|path| path.starts_with("/cop")));
    view! {
        <Show when=move || is_live_map.get()>
            <nav class="panel-switcher" aria-label="Live map panels">
                {LiveMapPanel::ALL.map(|panel| view! { <PanelSwitcherItem panel /> }).collect_view()}
            </nav>
        </Show>
    }
}

#[component]
fn PanelSwitcherItem(panel: LiveMapPanel) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let shown = use_shown_live_map_panel();
    let open_alerts = open_alert_count_memo(&state);
    let warnings_out_of_view = use_warnings_out_of_view();
    let hidden_warning = move || warnings_out_of_view.most_serious().filter(|_| shown.get() == panel);
    let choose = move |_| {
        // The mark is on the panel in view: one more tap there leads to what it stands for.
        if untrack(move || shown.get()) == panel {
            warnings_out_of_view.scroll_to_most_serious();
        }
        choose_live_map_panel(&state, shown, panel);
    };
    let open_alert_text = move || {
        let has_open_alerts = open_alerts.with(|count| count.total.is_some_and(|total| total > 0));
        (panel == LiveMapPanel::Alerts && has_open_alerts).then(|| open_alerts.with(|count| count.total_text())).flatten()
    };
    view! {
        <button
            type="button"
            class="panel-switcher-item"
            aria-current=move || (shown.get() == panel).then_some("true")
            on:click=choose
        >
            <span class="material-symbols-rounded" aria-hidden="true">{panel.icon()}</span>
            <span>
                {panel.title()}
                {move || open_alert_text().map(|count| view! {
                    " " <span class="panel-switcher-count">{count}</span>
                })}
            </span>
            {move || hidden_warning().map(|kind| view! {
                <span class=format!("panel-switcher-warning {}", kind.tone().class())>
                    <span class="material-symbols-rounded" aria-hidden="true">{kind.tone().problem_icon()}</span>
                    <span class="panel-switcher-warning-text">{format!(", warning above: {}", kind.headline())}</span>
                </span>
            })}
        </button>
    }
}

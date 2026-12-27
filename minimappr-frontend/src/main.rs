// The Field PWA build mounts `field::FieldApp` instead of the COP `App`, so
// most COP modules are unreferenced there; that is expected, not dead code.
#![cfg_attr(feature = "field-pwa", allow(dead_code, unused_imports))]

mod address_bar;
mod analysis_filters;
mod api;
mod audio;
mod browser_time_zone;
mod camera_movements;
mod components;
mod event_text;
#[cfg(feature = "field-pwa")]
mod field;
mod inspector;
mod layers;
mod live_status;
mod map;
mod mock;
mod node_health;
mod pages;
mod panels;
mod prefs;
mod ptz_messages;
mod recording;
mod shell;
mod shown_time;
mod state;
mod ui;
mod url_encoding;
mod voice_labels;
mod workspace;
mod ws;

use address_bar::RedirectOutOfHistory;
use leptos::prelude::*;
use leptos_router::components::{ParentRoute, Route, Router, Routes};
use leptos_router::path;
use state::AppState;

fn main() {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Debug).ok();
    #[cfg(feature = "field-pwa")]
    mount_to_body(field::FieldApp);
    #[cfg(not(feature = "field-pwa"))]
    mount_to_body(App);
}

#[component]
fn App() -> impl IntoView {
    let state = AppState::new();
    provide_context(state.clone());
    audio::shared_player::provide_shared_player();
    camera_movements::provide_camera_movements();
    panels::alert_actions::provide_alert_work();
    workspace::live_map_panels::provide_shown_live_map_panel();
    shell::unsaved_reviews::ask_before_losing_reviews(state.review_drafts);
    workspace::zones::draft_watch::watch_zone_draft(&state);

    // Bootstrap WS + polling — live data flows regardless of which page is active.
    ws::start_ws(state.clone());
    api::start_polling(state.clone());
    mock::start_mock_feeds(state.clone());

    view! {
        <Router>
            <div class="app-shell">
                <shell::TopBar />
                <shell::StatusStrip />
                <Routes fallback=NotFound>
                    // Root → /cop
                    <Route path=path!("") view=|| view! { <RedirectOutOfHistory path="/cop" /> } />

                    <Route path=path!("/cop") view=pages::cop::CopPage />
                    <Route path=path!("/review") view=pages::review::ReviewPage />

                    <ParentRoute path=path!("/analysis") view=pages::analysis::AnalysisLayout>
                        <Route path=path!("")         view=pages::analysis::daily::DailyDetectionsView />
                        <Route path=path!("daily")    view=pages::analysis::daily::DailyDetectionsView />
                        <Route path=path!("labels")   view=pages::analysis::labels::LabelSummaryView />
                        <Route path=path!("labels/:id") view=pages::analysis::labels::LabelDetailView />
                        <Route path=path!("heatmap")  view=pages::analysis::heatmap::GeoHeatmapView />
                        <Route path=path!("calls")    view=pages::analysis::calls::CallListView />
                    </ParentRoute>

                    <ParentRoute path=path!("/audio") view=pages::audio::AudioLayout>
                        <Route path=path!("")            view=|| view! { <RedirectOutOfHistory path="/audio/record" /> } />
                        <Route path=path!("record")      view=pages::audio::recording::RecordingPage />
                        <Route path=path!("analysis")    view=pages::audio::AudioAnalysisPage />
                        <Route path=path!("d/:id")       view=pages::audio::AudioAnalysisPage />
                        <Route path=path!("t/:id")       view=pages::audio::TranscriptAnalysisPage />
                    </ParentRoute>

                    <ParentRoute path=path!("/settings") view=pages::settings::SettingsLayout>
                        <Route path=path!("")          view=pages::settings::config::ConfigView />
                        <Route path=path!("config")    view=pages::settings::config::ConfigView />
                        <Route path=path!("rules")     view=pages::settings::rules::RulesView />
                        <Route path=path!("overlays")  view=pages::settings::overlays::OverlaysView />
                        <Route path=path!("nodes")     view=pages::settings::nodes::NodesView />
                        <Route path=path!("nodes/:id") view=pages::settings::nodes::NodeDetailView />
                        <Route path=path!("pipeline")  view=pages::settings::pipeline::PipelineGraphView />
                        <Route path=path!("integrations") view=pages::settings::integrations::IntegrationsView />
                        <Route path=path!("server")    view=pages::settings::server::ServerDiagnosticsView />
                        <Route path=path!("logs")      view=pages::settings::logs::ServerLogsView />
                    </ParentRoute>
                </Routes>
                <audio::drawer::AudioAnalysisDrawer />
            </div>
            <div class="page-strips">
                <camera_movements::CameraStrip />
                <audio::shared_player::SharedPlayerBar />
            </div>
            <workspace::panel_switcher::PanelSwitcher />
        </Router>
    }
}

#[component]
fn NotFound() -> impl IntoView {
    view! {
        <div class="page-stub">
            <h2>"Page not found"</h2>
            <p>"That route doesn't exist — try Live map, Review, Analysis, Recordings or Settings above."</p>
        </div>
    }
}

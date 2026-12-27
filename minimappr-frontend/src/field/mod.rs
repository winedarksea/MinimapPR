//! Field Mode PWA (feature `field-pwa`; built by `trunk build --config
//! Trunk.field.toml`). A phone node without a server: mic capture through an
//! AudioWorklet, `minimappr-core` Stage-1 + clip codec + protocol + sealing
//! in wasm, BirdNET V3 through ONNX Runtime Web, and the relay client
//! (`minimappr-transport` web adapter). Server-backed `api.rs`/`ws.rs` are
//! replaced by the local shim in `mock::field_shim`.

mod browser_bindings;
mod field_configuration;
mod field_message_builders;
mod field_results;
mod field_signals;
mod group_coverage;
mod heard_age;
mod join_code_life;
mod join_code_state;
mod joiner_key_exchange;
mod page_announcement;
mod peer_detection_check;
mod phone_names;
mod relay_message_presenter;
mod relay_message_receiver;
mod results_feed;
mod results_panel;
mod session_notice;
mod session_phase;
mod slow_model_load;
mod sounds_underway;
mod stage1_capture_pipeline;

// The relay's browser adapter exists only on wasm32. Everything above also
// builds for the host, so `cargo test --features field-pwa` can test it.
#[cfg(target_arch = "wasm32")]
mod capture_controller;
#[cfg(target_arch = "wasm32")]
mod field_panels;
#[cfg(target_arch = "wasm32")]
mod host_join_code;
#[cfg(target_arch = "wasm32")]
mod relay_entry_support;
#[cfg(target_arch = "wasm32")]
mod relay_session_controller;
#[cfg(target_arch = "wasm32")]
mod session_panel;

use leptos::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::spawn_local;

use crate::mock::field_shim;
use crate::state::AppState;
use field_signals::FieldSignals;

#[cfg(not(target_arch = "wasm32"))]
#[component]
pub fn FieldApp() -> impl IntoView {
    "The Field page runs in a browser; this build is for unit tests."
}

#[cfg(target_arch = "wasm32")]
#[component]
pub fn FieldApp() -> impl IntoView {
    let app_state = AppState::new();
    provide_context(app_state.clone());
    field_shim::start_field_local_feeds(&app_state);
    let signals = FieldSignals::new();
    provide_context(signals);

    browser_bindings::register_service_worker(field_configuration::SERVICE_WORKER_URL);
    spawn_local(capture_controller::load_classifier(signals));

    view! {
        <main class="field-app">
            <header class="field-header">
                <h1>"MinimapPR Field"</h1>
                <session_panel::ConnectionBadge />
            </header>
            <session_panel::SessionNotice />
            <field_panels::IdentificationProblemPanel />
            <field_panels::SlowModelLoadNotice />
            <field_panels::ListeningPanel />
            <results_panel::ResultsPanel />
            <session_panel::SessionPanel />
            <field_panels::DiagnosticsPanel />
        </main>
    }
}

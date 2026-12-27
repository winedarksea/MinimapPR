//! Listening control, the problems that stop identification, and Diagnostics.
//! `data-testid` attributes are the contract the browser checks
//! (`tests/field-pwa.spec.js`) rely on.

use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

use super::capture_controller::{device_sample_index_now, load_classifier, start_microphone, stop_microphone};
use super::field_message_builders::build_heartbeat;
use super::field_signals::{FieldSignals, IdentificationProblem};
use super::relay_session_controller::{local_peer_id, send_sealed_message};
use crate::state::AppState;

fn field_signals() -> FieldSignals {
    expect_context::<FieldSignals>()
}

#[component]
pub fn IdentificationProblemPanel() -> impl IntoView {
    let signals = field_signals();
    move || {
        signals.identification_problem.get().map(|problem| {
            let model_missing = matches!(problem, IdentificationProblem::ModelUnavailable(_));
            view! {
                <section class="field-problem" role="alert" data-testid="identification-problem">
                    <p>{problem.text()}</p>
                    {model_missing.then(|| view! {
                        <button
                            data-testid="retry-model"
                            prop:disabled=move || signals.model_loading.get()
                            on:click=move |_| spawn_local(load_classifier(signals))
                        >
                            {move || if signals.model_loading.get() { "Loading the model" } else { "Load the model again" }}
                        </button>
                    })}
                </section>
            }
        })
    }
}

#[component]
pub fn SlowModelLoadNotice() -> impl IntoView {
    let signals = field_signals();
    move || {
        signals.slow_model_load.get().map(|text| view! { <p class="field-card" role="status" data-testid="slow-model-load">{text}</p> })
    }
}

#[component]
pub fn ListeningPanel() -> impl IntoView {
    let signals = field_signals();
    let app_state = expect_context::<AppState>();
    let toggle = move |_| {
        let app_state = app_state.clone();
        if signals.capture_running.get_untracked() {
            spawn_local(stop_microphone(signals));
        } else {
            spawn_local(start_microphone(signals, app_state));
        }
    };
    let starting = move || {
        (signals.capture_changing.get() && !signals.capture_running.get()).then(|| view! { <p role="status">"Starting the microphone"</p> })
    };
    let failure = move || {
        signals.microphone_failure.get().map(|error| {
            view! {
                <div class="field-problem" role="alert" data-testid="microphone-failure">
                    <p>"The microphone did not start: " {error}</p>
                    <p>"If the browser asks for permission to use the microphone, allow it. Then start it again."</p>
                </div>
            }
        })
    };
    view! {
        <section class="field-card">
            <button data-testid="mic-toggle" prop:disabled=move || signals.capture_changing.get() on:click=toggle>
                {move || if signals.capture_running.get() { "Stop microphone" } else { "Start microphone" }}
            </button>
            {starting}
            {failure}
        </section>
    }
}

/// Sends one heartbeat, which the other side logs. Only with a session key:
/// without one there is nothing to test.
#[component]
fn ConnectionTestButton() -> impl IntoView {
    let signals = field_signals();
    let heartbeat_sequence = RwSignal::new(0_u64);
    let send_heartbeat = move |_| {
        let Some(peer_id) = local_peer_id() else { return };
        heartbeat_sequence.update(|sequence| *sequence += 1);
        let message = build_heartbeat(
            peer_id,
            heartbeat_sequence.get_untracked(),
            device_sample_index_now(),
            signals.capture_gap_count.get_untracked(),
        );
        match send_sealed_message(&message) {
            Ok(()) => signals.log_relay(format!("sent sealed Heartbeat seq {}", heartbeat_sequence.get_untracked())),
            Err(error) => signals.log_relay(format!("send failed: {error}")),
        }
    };
    move || {
        signals.session_phase.get().session_key_installed().then(|| {
            view! { <button data-testid="send-heartbeat" on:click=send_heartbeat>"Test the connection"</button> }
        })
    }
}

#[component]
pub fn DiagnosticsPanel() -> impl IntoView {
    let signals = field_signals();
    let raw_guess = move || {
        signals.latest_classification.get().map_or_else(
            || "No classification yet".to_string(),
            |guess| {
                format!(
                    "{} ({}) {:.2} in {:.0} ms",
                    guess.common_name, guess.scientific_name, guess.score, guess.inference_milliseconds
                )
            },
        )
    };
    view! {
        <details class="field-card" data-testid="field-diagnostics">
            <summary>"Diagnostics"</summary>
            <h3>"Capture + Stage-1"</h3>
            <p data-testid="capture-status">{move || signals.capture_status.get()}</p>
            <dl class="field-stats">
                <dt>"Triggers"</dt><dd data-testid="stage1-trigger-count">{move || signals.stage1_trigger_count.get()}</dd>
                <dt>"Onsets"</dt><dd data-testid="stage1-onset-count">{move || signals.stage1_onset_count.get()}</dd>
                <dt>"Trigger"</dt><dd>{move || if signals.stage1_trigger_open.get() { "open" } else { "closed" }}</dd>
                <dt>"Contrast"</dt><dd>{move || format!("{:.1} dB", signals.stage1_last_contrast_db.get())}</dd>
                <dt>"Capture gaps"</dt><dd data-testid="capture-gap-count">{move || signals.capture_gap_count.get()}</dd>
                <dt>"Windows dropped"</dt><dd>{move || signals.windows_dropped_count.get()}</dd>
            </dl>
            <h3>"BirdNET V3"</h3>
            <p data-testid="birdnet-status">{move || signals.birdnet_status.get()}</p>
            <p>"Raw guess, also below the reporting threshold: " <span data-testid="latest-label">{raw_guess}</span></p>
            <p>
                "Clip (FLAC+MMCL): "
                <span data-testid="last-clip-bytes">
                    {move || signals.last_clip_bytes.get().map_or("none".to_string(), |bytes| format!("{bytes} B"))}
                </span>
            </p>
            <h3>"Relay"</h3>
            <p data-testid="relay-status">{move || signals.session_phase.get().status_text()}</p>
            <p>
                "Peers connected: "
                <span data-testid="relay-peer-count">
                    {move || signals.group_members.with(|members| members.reachable_peer_count(signals.session_phase.get()))}
                </span>
            </p>
            <p>
                "Session key: "
                <span data-testid="session-key-state">
                    {move || if signals.session_phase.get().session_key_installed() { "installed" } else { "none" }}
                </span>
                " · sealed received: "
                <span data-testid="sealed-received-count">{move || signals.relay_sealed_messages_received.get()}</span>
            </p>
            <ConnectionTestButton />
            <ul class="field-log" data-testid="relay-log">
                {move || signals.relay_message_log.get().into_iter().map(|line| view! { <li>{line}</li> }).collect_view()}
            </ul>
        </details>
    }
}

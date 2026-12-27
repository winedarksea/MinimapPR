use crate::recording::api;
use crate::recording::capture_format_options::FormatOptions;
use crate::recording::object_export_presentation::{format_duration_compact, stop_reason_notice};
use crate::recording::{CameraDevice, StartRecordingRequest};
use crate::state::{AppState, PolledFeed};
use crate::workspace::dock_section::{section_status_memo, FeedNotice};
use crate::workspace::section_status::SectionStatus;
use futures::future::{AbortHandle, Abortable};
use futures::StreamExt;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

const DEFAULT_FINAL_TRACKS_SETTLE_SECONDS: f64 = 30.0;

// ── Top-level page ───────────────────────────────────────────────

#[component]
pub fn RecordingPage() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");

    // ── Configuration signals ──
    let selected_node_id = RwSignal::new(String::new());
    let include_iamf = RwSignal::new(false);
    let include_video = RwSignal::new(false);
    // Calibration capture: raw multichannel audio from all nodes for
    // ground-truth training bundles (no video/IAMF render).
    let calibration_mode = RwSignal::new(false);
    // Camera source: populated from API or typed manually.
    let camera_source = RwSignal::new(String::new());
    let cameras: RwSignal<Vec<CameraDevice>> = RwSignal::new(vec![]);
    let cameras_loaded = RwSignal::new(false);

    // ── Session / error state ──
    let session_error: RwSignal<Option<String>> = RwSignal::new(None);

    // Seed selected_node_id from the first available node once nodes load.
    let nodes = state.nodes;
    Effect::new(move |_| {
        let ns = nodes.get();
        if !ns.is_empty() && selected_node_id.get_untracked().is_empty() {
            selected_node_id.set(ns[0].node_id.clone());
        }
    });

    // Load camera list once on mount.
    spawn_local(async move {
        if let Ok(devs) = api::fetch_cameras().await {
            if !devs.is_empty() {
                camera_source.set(devs[0].id.clone());
            }
            cameras.set(devs);
        }
        cameras_loaded.set(true);
    });

    view! {
        <div class="recording-page">
            <div class="recording-config-card">
                <h3 class="section-title">"Spatial Recording"</h3>

                <div class="form-row">
                    <label class="form-label">"Mode"</label>
                    <div class="format-checks">
                        <label
                            class="check-item"
                            title="Capture raw multichannel audio from every registered node, plus geometry + environment metadata, for ground-truth training bundles"
                        >
                            <input
                                type="checkbox"
                                prop:checked=move || calibration_mode.get()
                                on:change=move |ev| calibration_mode.set(event_target_checked(&ev))
                            />
                            <span>"Calibration capture (all nodes, raw multichannel)"</span>
                            <span class="badge">"training"</span>
                        </label>
                    </div>
                </div>

                {move || if calibration_mode.get() {
                    view! {
                        <p class="muted calibration-mode-note">
                            "Raw per-microphone audio from every node is captured for the "
                            "session window. Add ground-truth events afterwards in the "
                            "library below, then download the replayable bundle."
                        </p>
                    }.into_any()
                } else {
                    view! {
                        <ListenerSelector selected_node_id />

                        <FormatOptions
                            include_iamf
                            include_video
                            camera_source
                            cameras
                            cameras_loaded
                        />
                    }.into_any()
                }}

                <RecordingControls
                    selected_node_id
                    include_iamf
                    include_video
                    camera_source
                    calibration_mode
                    session_error
                />
            </div>

            <crate::pages::audio::recordings_library::RecordingsLibrary />
        </div>
    }
}

// ── Listener location selector ───────────────────────────────────

#[component]
fn ListenerSelector(selected_node_id: RwSignal<String>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let nodes = state.nodes;
    let status = section_status_memo(Some(PolledFeed::Nodes), Signal::derive(move || nodes.with(Vec::len)));

    view! {
        <FeedNotice feed=PolledFeed::Nodes status />
        <div class="form-row">
            <label class="form-label">"Listener location"</label>
            {move || {
                let ns = nodes.get();
                if ns.is_empty() {
                    let text = match status.get() {
                        SectionStatus::Loading => "Loading the nodes…",
                        SectionStatus::Empty => "No nodes available — connect a node to proceed.",
                        _ => "The list of nodes could not be loaded.",
                    };
                    view! { <span class="muted">{text}</span> }.into_any()
                } else {
                    view! {
                        <select
                            class="form-select"
                            on:change=move |ev| {
                                selected_node_id.set(event_target_value(&ev));
                            }
                        >
                            {ns.iter().map(|n| {
                                let id = n.node_id.clone();
                                let label = n.metadata
                                    .as_ref()
                                    .and(None::<String>)  // future: node label field
                                    .unwrap_or_else(|| id.clone());
                                                let pos_str = n.position_m.as_ref()
                                    .filter(|p| p.len() >= 2)
                                    .map(|p| format!(" ({:.1}, {:.1})", p[0], p[1]))
                                    .unwrap_or_default();
                                let display = format!("{label}{pos_str}");
                                view! {
                                    <option
                                        value=id.clone()
                                        selected=move || selected_node_id.get() == id
                                    >
                                        {display}
                                    </option>
                                }
                                .into_any()
                            }).collect::<Vec<_>>()}
                        </select>
                    }.into_any()
                }
            }}
        </div>
    }
}

// ── Recording controls (start / stop / status) ───────────────────

#[component]
fn RecordingControls(
    selected_node_id: RwSignal<String>,
    include_iamf: RwSignal<bool>,
    include_video: RwSignal<bool>,
    camera_source: RwSignal<String>,
    calibration_mode: RwSignal<bool>,
    session_error: RwSignal<Option<String>>,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let active_recording = state.active_recording;
    let recordings_library_refresh_tick = state.recordings_library_refresh_tick;
    let final_tracks_settle_seconds = RwSignal::new(DEFAULT_FINAL_TRACKS_SETTLE_SECONDS);
    // Session cap (object_recording_max_duration_seconds); None until the config loads.
    let max_duration_seconds: RwSignal<Option<f64>> = RwSignal::new(None);

    // Read the server settings rather than baking defaults into the UI; both
    // are configurable for deployments with different buffering / disk budgets.
    spawn_local(async move {
        match api::fetch_recording_timing_limits().await {
            Ok(limits) => {
                final_tracks_settle_seconds.set(limits.final_tracks_settle_seconds);
                max_duration_seconds.set(Some(limits.max_duration_seconds));
            }
            Err(error) => log::warn!("recording timing limits unavailable: {error}"),
        }
    });

    let now_ms: RwSignal<f64> = RwSignal::new(js_sys::Date::now());
    let (timer_abort_handle, timer_abort_registration) = AbortHandle::new_pair();
    spawn_local(async move {
        let mut stream = gloo_timers::future::IntervalStream::new(1_000);
        let timer_loop = async move {
            while stream.next().await.is_some() {
                now_ms.set(js_sys::Date::now());
            }
        };
        let _ = Abortable::new(timer_loop, timer_abort_registration).await;
    });
    on_cleanup(move || timer_abort_handle.abort());

    let is_busy = move || {
        active_recording
            .get()
            .map(|s| s.status.is_active())
            .unwrap_or(false)
    };

    let can_start =
        move || (calibration_mode.get() || !selected_node_id.get().is_empty()) && !is_busy();

    let status_label = move || {
        active_recording
            .get()
            .map(|s| s.status.label().to_string())
            .unwrap_or_else(|| "Idle".into())
    };

    let on_start = move |_| {
        let calibration = calibration_mode.get_untracked();
        let node_id = selected_node_id.get_untracked();
        if node_id.is_empty() && !calibration {
            session_error.set(Some("Select a listener node first.".into()));
            return;
        }
        session_error.set(None);
        let req = if calibration {
            StartRecordingRequest {
                // Backend captures all registered nodes; the sentinel key marks
                // the session as node-independent.
                listener_node_id: "calibration".into(),
                include_ambisonics: false,
                include_iamf: false,
                include_video: false,
                camera_source: None,
                capture_kind: "calibration".into(),
            }
        } else {
            StartRecordingRequest {
                listener_node_id: node_id,
                include_ambisonics: true,
                include_iamf: include_iamf.get_untracked(),
                include_video: include_video.get_untracked(),
                camera_source: {
                    let s = camera_source.get_untracked();
                    if s.is_empty() {
                        None
                    } else {
                        Some(s)
                    }
                },
                capture_kind: "recording".into(),
            }
        };
        spawn_local(async move {
            match api::start_recording(req).await {
                Ok(session) => {
                    active_recording.set(Some(session));
                    session_error.set(None);
                }
                Err(e) => session_error.set(Some(e)),
            }
        });
    };

    let on_stop = move |_| {
        let session_id = active_recording
            .get_untracked()
            .map(|s| s.session_id.clone())
            .unwrap_or_default();
        if session_id.is_empty() {
            return;
        }
        session_error.set(None);
        spawn_local(async move {
            match api::stop_recording(&session_id).await {
                Ok(session) => {
                    active_recording.set(Some(session));
                    session_error.set(None);
                    poll_recording_until_finished(
                        session_id,
                        active_recording,
                        session_error,
                        recordings_library_refresh_tick,
                    )
                    .await;
                }
                Err(e) => session_error.set(Some(e)),
            }
        });
    };

    view! {
        <div class="recording-controls">
            {move || {
                let busy = is_busy();
                if busy {
                    let session = active_recording.get().unwrap();
                    let secs = recording_elapsed_seconds(&session, now_ms.get());
                    let elapsed_str = format!(
                        "{:02}:{:02}:{:02}",
                        secs / 3600,
                        (secs % 3600) / 60,
                        secs % 60
                    );
                    view! {
                        <div class="active-session-banner">
                            <span class="rec-dot"></span>
                            <span class="rec-status">{status_label()}</span>
                            <span class="rec-elapsed">{elapsed_str}</span>
                            {(session.capture_kind != "calibration").then(|| max_duration_seconds.get().map(|cap| view! {
                                <span class="rec-max-duration" title="Recording auto-stops at this cap">
                                    "/ max " {format_duration_compact(cap)}
                                </span>
                            }))}
                            <div class="rec-format-badges">
                                {if session.capture_kind == "calibration" {
                                    view! {
                                        <span class="badge badge--active">"Calibration"</span>
                                        <span class="badge">"all nodes"</span>
                                    }.into_any()
                                } else {
                                    view! {
                                        <span class="badge badge--active">"Ambisonics"</span>
                                        {session.include_iamf.then(|| view! {
                                            <span class="badge badge--active">"IAMF"</span>
                                        })}
                                        {session.include_video.then(|| view! {
                                            <span class="badge badge--active">"Video"</span>
                                        })}
                                    }.into_any()
                                }}
                            </div>
                            {matches!(session.status, crate::recording::RecordingStatus::AwaitingFinalTracks).then(|| {
                                let seconds = format_settle_seconds(final_tracks_settle_seconds.get());
                                view! {
                                    <p class="rec-finalization-note">
                                        "Waiting about " {seconds} " for late audio and detections to arrive before saving."
                                    </p>
                                }
                            })}
                        </div>
                    }.into_any()
                } else {
                    ().into_any()
                }
            }}

            <div class="recording-btn-row">
                {move || if is_busy() {
                    view! {
                        <button class="btn-record btn-record--stop" on:click=on_stop>
                            <span class="material-symbols-rounded">"stop_circle"</span>
                            "Stop Recording"
                        </button>
                    }.into_any()
                } else {
                    view! {
                        <button
                            class="btn-record btn-record--start"
                            disabled=move || !can_start()
                            on:click=on_start
                        >
                            <span class="material-symbols-rounded">"fiber_manual_record"</span>
                            "Start Recording"
                        </button>
                    }.into_any()
                }}
            </div>

            {move || (!is_busy()).then(|| max_duration_seconds.get().map(|cap| view! {
                <p class="rec-max-duration-note">
                    "Recordings auto-stop after " {format_duration_compact(cap)} "."
                </p>
            }))}
            {move || active_recording.get()
                .filter(|session| !session.status.is_active())
                .and_then(|session| stop_reason_notice(session.stop_reason.as_deref(), session.duration_seconds))
                .map(|notice| view! { <p class="rec-stop-reason">{notice}</p> })}

            {move || session_error.get().map(|err| view! {
                <p class="recording-error">{err}</p>
            })}
        </div>
    }
}

fn recording_elapsed_seconds(session: &crate::recording::RecordingSession, now_ms: f64) -> u32 {
    let end_ms = session.ended_at_ms.unwrap_or(now_ms);
    let elapsed_ms = (end_ms - session.started_at_ms).max(0.0);
    (elapsed_ms / 1_000.0).floor() as u32
}

async fn poll_recording_until_finished(
    session_id: String,
    active_recording: RwSignal<Option<crate::recording::RecordingSession>>,
    session_error: RwSignal<Option<String>>,
    recordings_library_refresh_tick: RwSignal<u64>,
) {
    for _ in 0..120 {
        TimeoutFuture::new(1_000).await;
        match api::fetch_recording(&session_id).await {
            Ok(session) => {
                let finished = !session.status.is_active();
                active_recording.set(Some(session));
                session_error.set(None);
                if finished {
                    recordings_library_refresh_tick.update(|tick| *tick = tick.wrapping_add(1));
                    break;
                }
            }
            Err(error) => {
                session_error.set(Some(error));
                break;
            }
        }
    }
}

fn format_settle_seconds(seconds: f64) -> String {
    if (seconds.fract()).abs() < f64::EPSILON {
        format!("{} seconds", seconds as u64)
    } else {
        format!("{seconds:.1} seconds")
    }
}

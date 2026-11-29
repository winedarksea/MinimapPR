use crate::recording::api;
use crate::recording::ground_truth_panel::GroundTruthPanel;
use crate::recording::object_export_panel::ObjectExportPanel;
use crate::recording::object_export_presentation::stop_reason_notice;
use crate::recording::{RecordingLibraryEntry, RecordingStatus};
use crate::state::AppState;
use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

// ── Library component ────────────────────────────────────────────

#[component]
pub fn RecordingsLibrary() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let entries: RwSignal<Vec<RecordingLibraryEntry>> = RwSignal::new(vec![]);
    let loading = RwSignal::new(true);
    let error: RwSignal<Option<String>> = RwSignal::new(None);

    let load = move || {
        loading.set(true);
        error.set(None);
        spawn_local(async move {
            match api::fetch_recordings().await {
                Ok(list) => {
                    entries.set(list);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    };

    // Initial fetch on mount.
    load();

    // Recording finalization happens asynchronously. The controls (and live
    // status updates) bump this tick once it completes, keeping this library
    // current without making users manually refresh it.
    let recordings_library_refresh_tick = state.recordings_library_refresh_tick;
    Effect::new(move |_| {
        if recordings_library_refresh_tick.get() > 0 {
            load();
        }
    });

    view! {
        <div class="recordings-library">
            <div class="library-header">
                <h3 class="section-title">"Past Recordings"</h3>
                <button
                    class="btn-sm"
                    on:click=move |_| load()
                    title="Refresh recordings list"
                >
                    <span class="material-symbols-rounded">"refresh"</span>
                    "Refresh"
                </button>
            </div>

            {move || if loading.get() {
                view! { <p class="muted">"Loading…"</p> }.into_any()
            } else if let Some(err) = error.get() {
                view! {
                    <div class="library-error">
                        <p class="muted">{err}</p>
                        <button class="btn-sm" on:click=move |_| load()>"Retry"</button>
                    </div>
                }.into_any()
            } else if entries.get().is_empty() {
                view! {
                    <p class="muted">"No recordings yet. Start a new recording above."</p>
                }.into_any()
            } else {
                view! {
                    <div class="library-table-wrap">
                        <table class="library-table">
                            <thead>
                                <tr>
                                    <th>"Started"</th>
                                    <th>"Duration"</th>
                                    <th>"Listener"</th>
                                    <th>"Formats"</th>
                                    <th>"Size"</th>
                                    <th>"Actions"</th>
                                </tr>
                            </thead>
                            <tbody>
                                {move || entries.get().into_iter().map(|entry| {
                                    view! { <RecordingRow entry entries /> }
                                }).collect::<Vec<_>>()}
                            </tbody>
                        </table>
                    </div>
                }.into_any()
            }}
        </div>
    }
}

// ── Single row ───────────────────────────────────────────────────

#[component]
fn RecordingRow(
    entry: RecordingLibraryEntry,
    entries: RwSignal<Vec<RecordingLibraryEntry>>,
) -> impl IntoView {
    let confirm_delete = RwSignal::new(false);
    let deleting = RwSignal::new(false);
    let row_error: RwSignal<Option<String>> = RwSignal::new(None);

    let started = format_ms(entry.started_at_ms);
    let duration = entry
        .duration_seconds
        .map(format_duration)
        .unwrap_or_else(|| "—".into());
    let listener = entry.listener_node_id.clone();
    let size = entry
        .size_bytes
        .map(format_bytes)
        .unwrap_or_else(|| "—".into());
    let is_completed = matches!(entry.status, RecordingStatus::Completed);
    let is_calibration = entry.capture_kind == "calibration";
    let show_ground_truth = RwSignal::new(false);
    let bundle_url = api::calibration_bundle_url(&entry.session_id);
    let sid_for_gt = entry.session_id.clone();
    // Object recordings (finished, non-calibration) expose the manifest-driven
    // object list + per-format exports in an expandable row.
    let has_object_exports = !is_calibration
        && matches!(entry.status, RecordingStatus::Completed | RecordingStatus::Failed);
    let show_object_exports = RwSignal::new(false);
    let sid_for_objects = entry.session_id.clone();
    let stop_notice = stop_reason_notice(entry.stop_reason.as_deref(), entry.duration_seconds);

    let ambi_url = api::download_url(&entry.session_id, "ambisonics");
    let object_url = api::download_url(&entry.session_id, "object");
    let iamf_url = api::download_url(&entry.session_id, "iamf");
    let visual_url = api::download_url(&entry.session_id, "visual");
    let video_url = api::download_url(&entry.session_id, "video");
    let show_object = entry.object_available;
    let show_iamf = entry.iamf_available;
    let show_visual = entry.visual_available;
    let show_video = entry.video_available;
    let error_message = entry.error_message.clone();
    // Clone session_id for use in the reactive delete closure.
    let sid_for_delete = entry.session_id.clone();

    view! {
        <tr>
            <td class="td-mono">{started}</td>
            <td class="td-mono">{duration}</td>
            <td class="td-node">{listener}</td>
            <td>
                <div class="format-badges">
                    {is_calibration.then(|| view! {
                        <span class="badge badge--calibration">"Calibration"</span>
                    })}
                    {(!is_calibration && entry.ambisonics_available).then(|| view! {
                        <span class="badge">"Ambi"</span>
                    })}
                    {show_iamf.then(|| view! {
                        <span class="badge">"IAMF"</span>
                    })}
                    {show_object.then(|| view! {
                        <span class="badge">"Obj"</span>
                    })}
                    {show_visual.then(|| view! {
                        <span class="badge">"Visual"</span>
                    })}
                    {show_video.then(|| view! {
                        <span class="badge">"Video"</span>
                    })}
                    {(!is_completed).then(|| view! {
                        <span class="badge badge--dim">{entry.status.label()}</span>
                    })}
                    {stop_notice.clone().map(|notice| view! {
                        <span class="badge badge--warn" title="Session stop reason">{notice}</span>
                    })}
                </div>
                {error_message.clone().filter(|msg| !msg.is_empty()).map(|msg| view! {
                    <p class="row-error">{msg}</p>
                })}
            </td>
            <td class="td-mono">{size}</td>
            <td>
                <div class="row-actions">
                    {(is_completed && is_calibration).then({
                        let bundle_url = bundle_url.clone();
                        move || view! {
                            <a class="btn-sm" href=bundle_url.clone() download
                               title="Replayable calibration bundle (audio + geometry + ground truth)">
                                "↓ Bundle"
                            </a>
                        }
                    })}
                    {is_calibration.then(|| view! {
                        <button
                            class="btn-sm"
                            class:btn-sm--active=move || show_ground_truth.get()
                            on:click=move |_| show_ground_truth.update(|v| *v = !*v)
                        >
                            <span class="material-symbols-rounded">"my_location"</span>
                            "Ground Truth"
                        </button>
                    })}
                    {has_object_exports.then(|| view! {
                        <button
                            class="btn-sm"
                            class:btn-sm--active=move || show_object_exports.get()
                            on:click=move |_| show_object_exports.update(|v| *v = !*v)
                            title="Object list, per-format downloads and re-render"
                        >
                            <span class="material-symbols-rounded">"spatial_audio"</span>
                            "Objects"
                        </button>
                    })}
                    {(is_completed && !is_calibration).then({
                        let ambi_url = ambi_url.clone();
                        move || view! {
                            <a class="btn-sm" href=ambi_url.clone() download>
                                "↓ Ambi"
                            </a>
                        }
                    })}
                    {(is_completed && show_object).then({
                        let object_url = object_url.clone();
                        move || view! {
                            <a class="btn-sm" href=object_url.clone() download>
                                "↓ Obj"
                            </a>
                        }
                    })}
                    {(is_completed && show_iamf).then({
                        let iamf_url = iamf_url.clone();
                        move || view! {
                            <a class="btn-sm" href=iamf_url.clone() download>
                                "↓ IAMF"
                            </a>
                        }
                    })}
                    {(is_completed && show_visual).then({
                        let visual_url = visual_url.clone();
                        move || view! {
                            <a class="btn-sm" href=visual_url.clone() download>
                                "↓ Visual"
                            </a>
                        }
                    })}
                    {(is_completed && show_video).then({
                        let video_url = video_url.clone();
                        move || view! {
                            <a class="btn-sm" href=video_url.clone() download>
                                "↓ Video"
                            </a>
                        }
                    })}
                    {move || if confirm_delete.get() {
                        let sid = sid_for_delete.clone();
                        view! {
                            <button
                                class="btn-sm btn-sm--danger"
                                disabled=move || deleting.get()
                                on:click=move |_| {
                                    deleting.set(true);
                                    let sid = sid.clone();
                                    spawn_local(async move {
                                        match api::delete_recording(&sid).await {
                                            Ok(()) => {
                                                entries.update(|list| {
                                                    list.retain(|e| e.session_id != sid)
                                                });
                                            }
                                            Err(e) => {
                                                row_error.set(Some(e));
                                                deleting.set(false);
                                                confirm_delete.set(false);
                                            }
                                        }
                                    });
                                }
                            >
                                {move || if deleting.get() { "Deleting…" } else { "Confirm" }}
                            </button>
                            <button
                                class="btn-sm"
                                on:click=move |_| confirm_delete.set(false)
                            >
                                "Cancel"
                            </button>
                        }.into_any()
                    } else {
                        view! {
                            <button
                                class="btn-sm btn-sm--danger"
                                on:click=move |_| confirm_delete.set(true)
                            >
                                "Delete"
                            </button>
                        }.into_any()
                    }}
                </div>
                {move || row_error.get().map(|e| view! {
                    <p class="row-error">{e}</p>
                })}
            </td>
        </tr>
        {has_object_exports.then(|| view! {
            <tr class="object-export-row" class:hidden=move || !show_object_exports.get()>
                <td colspan="6">
                    {move || show_object_exports.get().then({
                        let session_id = sid_for_objects.clone();
                        move || view! { <ObjectExportPanel session_id=session_id.clone() /> }
                    })}
                </td>
            </tr>
        })}
        {is_calibration.then(|| view! {
            <tr class="ground-truth-row" class:hidden=move || !show_ground_truth.get()>
                <td colspan="6">
                    {move || show_ground_truth.get().then({
                        let session_id = sid_for_gt.clone();
                        move || view! { <GroundTruthPanel session_id=session_id.clone() /> }
                    })}
                </td>
            </tr>
        })}
    }
}

// ── Formatting helpers ────────────────────────────────────────────

fn format_ms(ms: f64) -> String {
    let d = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms));
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}",
        d.get_full_year(),
        d.get_month() + 1,
        d.get_date(),
        d.get_hours(),
        d.get_minutes(),
    )
}

fn format_duration(secs: f64) -> String {
    let s = secs as u64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

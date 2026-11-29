//! Per-session object recording panel: the object list (one row per extracted
//! source), per-format download buttons with their render status, and a
//! re-render button that polls `render-status` until the job finishes.

use super::object_export_api::{fetch_render_status, fetch_session_manifest, request_rerender};
use super::object_export_presentation::{
    download_availability, format_duration_compact, object_active_seconds,
    object_diagnostics_badge, object_display_label, ObjectDiagnosticsSeverity,
};
use super::object_export_types::{ManifestObjectEntry, RecordingRenderStatus, SessionManifest};
use super::object_export_urls::{object_export_download_url, OBJECT_EXPORT_DOWNLOADS};
use futures::future::{AbortHandle, Abortable};
use futures::StreamExt;
use gloo_timers::future::IntervalStream;
use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

/// Polling cadence for `render-status` while a render/re-render is in flight.
#[derive(Clone, Copy, Debug)]
pub struct ObjectExportPollingConfig {
    /// A re-render of a long session takes minutes; 2 s keeps the UI current
    /// without loading the API process.
    pub render_status_poll_interval_ms: u32,
}

pub const OBJECT_EXPORT_POLLING: ObjectExportPollingConfig = ObjectExportPollingConfig {
    render_status_poll_interval_ms: 2_000,
};

#[component]
pub fn ObjectExportPanel(session_id: String) -> impl IntoView {
    let render_status: RwSignal<Option<RecordingRenderStatus>> = RwSignal::new(None);
    let render_status_error: RwSignal<Option<String>> = RwSignal::new(None);
    let manifest: RwSignal<Option<SessionManifest>> = RwSignal::new(None);
    let manifest_error: RwSignal<Option<String>> = RwSignal::new(None);
    let rerender_error: RwSignal<Option<String>> = RwSignal::new(None);
    let rerender_requesting = RwSignal::new(false);
    // True while a render is in flight; the poll loop refreshes status only then.
    let polling_render_status = RwSignal::new(false);

    let session_id = StoredValue::new(session_id);

    let load_manifest = move || {
        let session_id = session_id.get_value();
        spawn_local(async move {
            match fetch_session_manifest(&session_id).await {
                Ok(loaded) => {
                    manifest.try_set(Some(loaded));
                    manifest_error.try_set(None);
                }
                Err(error) => {
                    manifest.try_set(None);
                    manifest_error.try_set(Some(error));
                }
            }
        });
    };

    // Refresh render status; when an in-flight render has just finished, reload
    // the manifest so the object list and download buttons reflect it.
    let refresh_render_status = move || {
        let session_id = session_id.get_value();
        spawn_local(async move {
            match fetch_render_status(&session_id).await {
                Ok(status) => {
                    let in_flight = status.render_in_flight();
                    let was_polling = polling_render_status.get_untracked();
                    render_status.try_set(Some(status));
                    render_status_error.try_set(None);
                    polling_render_status.try_set(in_flight);
                    if was_polling && !in_flight {
                        load_manifest();
                    }
                }
                Err(error) => {
                    render_status_error.try_set(Some(error));
                }
            }
        });
    };

    refresh_render_status();
    load_manifest();

    let (poll_abort_handle, poll_abort_registration) = AbortHandle::new_pair();
    spawn_local(async move {
        let mut ticks = IntervalStream::new(OBJECT_EXPORT_POLLING.render_status_poll_interval_ms);
        let poll_loop = async move {
            while ticks.next().await.is_some() {
                if polling_render_status.try_get_untracked().unwrap_or(false) {
                    refresh_render_status();
                }
            }
        };
        let _ = Abortable::new(poll_loop, poll_abort_registration).await;
    });
    on_cleanup(move || poll_abort_handle.abort());

    let on_rerender = move |_| {
        rerender_requesting.set(true);
        rerender_error.set(None);
        let session_id = session_id.get_value();
        spawn_local(async move {
            match request_rerender(&session_id).await {
                Ok(_accepted) => {
                    polling_render_status.try_set(true);
                    refresh_render_status();
                }
                Err(error) => {
                    rerender_error.try_set(Some(error));
                }
            }
            rerender_requesting.try_set(false);
        });
    };

    // Ok(()) = re-render allowed; Err(reason) = disabled with tooltip.
    let rerender_availability = move || -> Result<(), String> {
        if rerender_requesting.get() {
            return Err("Requesting re-render…".into());
        }
        match render_status.get() {
            None => Err("Render status not loaded".into()),
            Some(status) if status.render_in_flight() => Err("Render in progress".into()),
            Some(status) if !status.raw_store_available => {
                Err("Raw store not available (never written or removed by retention)".into())
            }
            Some(_) => Ok(()),
        }
    };

    view! {
        <div class="object-export-panel">
            <div class="object-export-header">
                <h4 class="object-export-title">
                    <span class="material-symbols-rounded">"spatial_audio"</span>
                    "Objects & exports"
                </h4>
                <span class="object-export-summary">{move || render_summary(render_status.get(), manifest.get())}</span>
                <button
                    class="btn-sm"
                    disabled=move || rerender_availability().is_err()
                    title=move || match rerender_availability() {
                        Ok(()) => "Re-render every enabled format from the stored raw audio".to_string(),
                        Err(reason) => reason,
                    }
                    on:click=on_rerender
                >
                    <span class="material-symbols-rounded">"autorenew"</span>
                    {move || if polling_render_status.get() { "Rendering…" } else { "Re-render" }}
                </button>
            </div>

            <div class="object-export-downloads">
                {OBJECT_EXPORT_DOWNLOADS.iter().map(|download| {
                    let download = *download;
                    let url = object_export_download_url(&session_id.get_value(), &download);
                    move || {
                        let availability = download_availability(
                            &download,
                            render_status.get().as_ref(),
                            manifest.get().as_ref(),
                            manifest_error.get().as_deref(),
                        );
                        match availability {
                            Ok(()) => view! {
                                <a class="btn-sm" href=url.clone() download title=download.description>
                                    "↓ " {download.button_label}
                                </a>
                            }.into_any(),
                            Err(reason) => view! {
                                <button class="btn-sm" disabled title=reason>
                                    "↓ " {download.button_label}
                                </button>
                            }.into_any(),
                        }
                    }
                }).collect::<Vec<_>>()}
            </div>

            {move || render_status.get()
                .and_then(|status| status.render_errors.get("pipeline").cloned())
                .map(|error| view! { <p class="row-error">"Render pipeline: " {error}</p> })}
            {move || render_status_error.get().map(|error| view! { <p class="row-error">{error}</p> })}
            {move || rerender_error.get().map(|error| view! { <p class="row-error">{error}</p> })}

            {move || match (manifest.get(), manifest_error.get()) {
                (Some(loaded), _) => view! { <ObjectList manifest=loaded /> }.into_any(),
                (None, Some(error)) => view! { <span class="object-export-empty">{error}</span> }.into_any(),
                (None, None) => view! { <span class="object-export-empty">"Loading manifest…"</span> }.into_any(),
            }}
        </div>
    }
}

fn render_summary(
    status: Option<RecordingRenderStatus>,
    manifest: Option<SessionManifest>,
) -> String {
    let mut parts = Vec::new();
    if let Some(manifest) = &manifest {
        parts.push(format!(
            "{} · {} node(s)",
            format_duration_compact((manifest.end_time_ns - manifest.start_time_ns) as f64 / 1e9),
            manifest.node_ids.len()
        ));
    }
    if let Some(backend) = status
        .as_ref()
        .and_then(|status| status.render_backend.clone())
    {
        parts.push(format!("backend {backend}"));
    }
    if manifest
        .as_ref()
        .is_some_and(|manifest| manifest.is_rerender)
    {
        parts.push("re-rendered".into());
    }
    parts.join(" · ")
}

#[component]
fn ObjectList(manifest: SessionManifest) -> impl IntoView {
    let bed = &manifest.bed;
    let bed_line = format!(
        "Bed: residual order {} ({} ch, {}) · mixdown order {}",
        bed.ambisonic_order,
        bed.channel_count,
        if bed.residual_bed_mic_domain {
            "mic-domain residual"
        } else {
            "scene bed"
        },
        bed.mixdown_ambisonic_order
    );
    let notes = manifest.notes.clone();
    let objects = manifest.objects.clone();
    view! {
        <p class="object-export-bed">{bed_line}</p>
        {notes.into_iter().map(|note| view! { <p class="object-export-note">{note}</p> }).collect::<Vec<_>>()}
        {if objects.is_empty() {
            view! { <span class="object-export-empty">"No objects extracted (bed only)."</span> }.into_any()
        } else {
            view! {
                <table class="object-export-table">
                    <thead>
                        <tr>
                            <th>"Object"</th>
                            <th>"Track"</th>
                            <th>"Active"</th>
                            <th>"Distance"</th>
                            <th>"Diagnostics"</th>
                        </tr>
                    </thead>
                    <tbody>
                        {objects.into_iter().map(|entry| view! { <ObjectRow entry /> }).collect::<Vec<_>>()}
                    </tbody>
                </table>
            }.into_any()
        }}
    }
}

#[component]
fn ObjectRow(entry: ManifestObjectEntry) -> impl IntoView {
    let label = object_display_label(&entry);
    let show_source_id = label != entry.source_id;
    let diagnostics = object_diagnostics_badge(&entry);
    let badge_class = match diagnostics.severity {
        ObjectDiagnosticsSeverity::Nominal => "badge badge--dim",
        ObjectDiagnosticsSeverity::Degraded => "badge badge--warn",
    };
    let (distance_text, distance_title) = if entry.distance_observed {
        ("measured", "Distance observed by multi-node localization")
    } else {
        (
            "nominal",
            "Single-node: direction only, nominal distance used",
        )
    };
    view! {
        <tr>
            <td>
                <span class="object-export-label">{label}</span>
                {show_source_id.then(|| view! { <span class="object-export-source-id">{entry.source_id.clone()}</span> })}
                {entry.label_category.clone().map(|category| view! { <span class="badge badge--dim">{category}</span> })}
            </td>
            <td class="td-mono">{entry.track_id.clone().unwrap_or_else(|| "—".into())}</td>
            <td class="td-mono">{format!("{:.1} s", object_active_seconds(&entry))}</td>
            <td><span class="badge badge--dim" title=distance_title>{distance_text}</span></td>
            <td><span class=badge_class title=diagnostics.tooltip>{diagnostics.badge_text}</span></td>
        </tr>
    }
}

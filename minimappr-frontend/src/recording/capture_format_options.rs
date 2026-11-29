//! Recording format checkboxes (ambisonics / IAMF / video) and the camera
//! source picker for the spatial recording page.

use crate::recording::CameraDevice;
use leptos::prelude::*;

// ── Format options (ambisonics / IAMF / video) ───────────────────

#[component]
pub fn FormatOptions(
    include_iamf: RwSignal<bool>,
    include_video: RwSignal<bool>,
    camera_source: RwSignal<String>,
    cameras: RwSignal<Vec<CameraDevice>>,
    cameras_loaded: RwSignal<bool>,
) -> impl IntoView {
    view! {
        <div class="form-row">
            <label class="form-label">"Formats"</label>
            <div class="format-checks">
                // Ambisonics is always enabled — it is the base spatial output.
                <label class="check-item check-item--disabled" title="First-order ambisonics B-Format WAV — always recorded">
                    <input type="checkbox" checked disabled />
                    <span>"Ambisonics B-Format"</span>
                    <span class="badge">"WAV"</span>
                </label>

                <label class="check-item" title="Encode B-Format through iamf-tools for object-based IAMF delivery">
                    <input
                        type="checkbox"
                        prop:checked=move || include_iamf.get()
                        on:change=move |ev| include_iamf.set(event_target_checked(&ev))
                    />
                    <span>"IAMF"</span>
                    <span class="badge">"iamf-tools"</span>
                </label>

                <label class="check-item" title="Capture video via ffmpeg for YouTube-ready upload">
                    <input
                        type="checkbox"
                        prop:checked=move || include_video.get()
                        on:change=move |ev| include_video.set(event_target_checked(&ev))
                    />
                    <span>"Video"</span>
                    <span class="badge">"ffmpeg"</span>
                </label>
            </div>
        </div>

        // Camera selector — shown only when video is enabled.
        {move || if include_video.get() {
            view! {
                <CameraSelector
                    camera_source
                    cameras
                    cameras_loaded
                />
            }.into_any()
        } else {
            ().into_any()
        }}
    }
}

// ── Camera source picker ─────────────────────────────────────────

#[component]
fn CameraSelector(
    camera_source: RwSignal<String>,
    cameras: RwSignal<Vec<CameraDevice>>,
    cameras_loaded: RwSignal<bool>,
) -> impl IntoView {
    view! {
        <div class="form-row form-row--indent">
            <label class="form-label">"Camera source"</label>
            {move || {
                let devs = cameras.get();
                if !cameras_loaded.get() {
                    return view! { <span class="muted">"Detecting cameras…"</span> }.into_any();
                }
                if devs.is_empty() {
                    // Backend not available or no cameras found — fall back to text entry.
                    view! {
                        <input
                            type="text"
                            class="form-input"
                            placeholder="Device ID or path (e.g. 0 or /dev/video0)"
                            prop:value=move || camera_source.get()
                            on:input=move |ev| camera_source.set(event_target_value(&ev))
                        />
                    }.into_any()
                } else {
                    view! {
                        <div class="camera-source-stack">
                            <select
                                class="form-select"
                                on:change=move |ev| camera_source.set(event_target_value(&ev))
                            >
                                {devs.iter().map(|d| {
                                    let id = d.id.clone();
                                    let label = format!("{} ({})", d.label, d.id);
                                    view! {
                                        <option
                                            value=id.clone()
                                            selected=move || camera_source.get() == id
                                        >{label}</option>
                                    }.into_any()
                                }).collect::<Vec<_>>()}
                            </select>
                            <div class="camera-source-id">
                                <span>"ID "</span>
                                <code>{move || camera_source.get()}</code>
                            </div>
                            <input
                                type="text"
                                class="form-input"
                                placeholder="Override camera ID"
                                prop:value=move || camera_source.get()
                                on:input=move |ev| camera_source.set(event_target_value(&ev))
                            />
                        </div>
                    }.into_any()
                }
            }}
        </div>
    }
}

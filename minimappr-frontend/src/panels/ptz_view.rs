use crate::api::snapshot_ptz_node;
use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// Pause between one frame arriving and the next request.
const NEXT_FRAME_DELAY_MS: u32 = 100;
/// Slower while the camera is not answering.
const RETRY_AFTER_ERROR_DELAY_MS: u32 = 3_000;

/// Snapshot-refresh live view for a PTZ-capable node: an `<img>` that asks for
/// the next frame once the current one has arrived, plus a "Capture still"
/// button that persists + links an evidence artifact.
///
/// The pending timer is owned by the component, so closing the view stops the
/// requests. Mount it outside any list that re-renders on live updates.
#[component]
pub fn PtzLiveView(
    node_id: String,
    track_id: Option<String>,
    /// Without it there is no close button, for pages where the view is permanent.
    #[prop(optional, into)] on_close: Option<Callback<()>>,
) -> impl IntoView {
    let refresh_tick: RwSignal<f64> = RwSignal::new(js_sys::Date::now());
    let capturing = RwSignal::new(false);
    let capture_error: RwSignal<Option<String>> = RwSignal::new(None);
    let captured_artifact_id: RwSignal<Option<String>> = RwSignal::new(None);

    let frame_failed = RwSignal::new(false);
    let pending_refresh: StoredValue<Option<Timeout>, LocalStorage> = StoredValue::new_local(None);
    let schedule_next_frame = move |delay_ms: u32| {
        pending_refresh.set_value(Some(Timeout::new(delay_ms, move || {
            refresh_tick.set(js_sys::Date::now());
        })));
    };
    // Dropping a gloo Timeout cancels it.
    on_cleanup(move || {
        pending_refresh.try_set_value(None);
    });

    let img_src = {
        let node_id = node_id.clone();
        move || {
            format!(
                "/api/v1/nodes/{}/effector/snapshot.jpg?t={}",
                js_sys::encode_uri_component(&node_id)
                    .as_string()
                    .unwrap_or_default(),
                refresh_tick.get()
            )
        }
    };

    let on_capture = {
        let node_id = node_id.clone();
        let track_id = track_id.clone();
        move |_| {
            let node_id = node_id.clone();
            let track_id = track_id.clone();
            capturing.set(true);
            capture_error.set(None);
            captured_artifact_id.set(None);
            spawn_local(async move {
                match snapshot_ptz_node(&node_id, track_id.as_deref()).await {
                    Ok(artifact_id) => {
                        captured_artifact_id.set(Some(artifact_id));
                    }
                    Err(e) => capture_error.set(Some(e)),
                }
                capturing.set(false);
            });
        }
    };

    view! {
        <div class="effector-live-view">
            <div class="effector-live-view-header">
                <span class="muted" style="font-size:0.8rem">{format!("Camera: {}", node_id)}</span>
                {on_close.map(|on_close| view! {
                    <button class="btn-sm" title="Close live view" on:click=move |_| on_close.run(())>
                        "✕"
                    </button>
                })}
            </div>
            <img
                class="effector-live-view-img"
                src=img_src
                alt="Live camera view"
                on:load=move |_| {
                    frame_failed.set(false);
                    schedule_next_frame(NEXT_FRAME_DELAY_MS);
                }
                on:error=move |_| {
                    frame_failed.set(true);
                    schedule_next_frame(RETRY_AFTER_ERROR_DELAY_MS);
                }
            />
            {move || frame_failed.get().then(|| view! {
                <span class="daily-error" role="status">"No picture from the camera. Retrying."</span>
            })}
            <div class="effector-live-view-actions">
                <button class="btn-sm" disabled=move || capturing.get() on:click=on_capture>
                    {move || if capturing.get() { "Capturing…" } else { "Capture still" }}
                </button>
                {move || captured_artifact_id.get().map(|id| view! {
                    <span style="color:var(--mmp-sys-color-ok);font-size:0.8rem">
                        {format!("Saved (artifact {})", id)}
                    </span>
                })}
                {move || capture_error.get().map(|e| view! {
                    <span class="daily-error">{e}</span>
                })}
            </div>
        </div>
    }
}

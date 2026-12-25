use crate::api::snapshot_ptz_node;
use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// Pause between one frame arriving and the next request.
const NEXT_FRAME_DELAY_MS: u32 = 100;
/// Slower while the camera is not answering.
const RETRY_AFTER_ERROR_DELAY_MS: u32 = 3_000;

/// Snapshot-refresh live view for a PTZ-capable node, plus a "Capture still"
/// button that persists + links an evidence artifact.
///
/// Frames alternate between two stacked `<img>`s: the hidden one loads the next
/// frame and comes to the front once it has arrived. A single `<img>` goes blank
/// for the half second each frame takes to load.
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
    let capturing = RwSignal::new(false);
    let capture_error: RwSignal<Option<String>> = RwSignal::new(None);
    let captured_artifact_id: RwSignal<Option<String>> = RwSignal::new(None);

    let frame_failed = RwSignal::new(false);
    let snapshot_url = format!(
        "/api/v1/nodes/{}/effector/snapshot.jpg",
        js_sys::encode_uri_component(&node_id)
            .as_string()
            .unwrap_or_default()
    );
    let next_frame_url = move || format!("{snapshot_url}?t={}", js_sys::Date::now());
    let slot_urls: [RwSignal<Option<String>>; 2] =
        [RwSignal::new(Some(next_frame_url())), RwSignal::new(None)];
    let front_slot = RwSignal::new(0_usize);

    let pending_refresh: StoredValue<Option<Timeout>, LocalStorage> = StoredValue::new_local(None);
    let load_frame_into_slot = move |slot: usize, delay_ms: u32| {
        let next_frame_url = next_frame_url.clone();
        pending_refresh.set_value(Some(Timeout::new(delay_ms, move || {
            slot_urls[slot].set(Some(next_frame_url()));
        })));
    };
    // Dropping a gloo Timeout cancels it.
    on_cleanup(move || {
        pending_refresh.try_set_value(None);
    });

    let frame_slots = [0_usize, 1].map(|slot| {
        let load_next = load_frame_into_slot.clone();
        let retry = load_frame_into_slot.clone();
        view! {
            <img
                class="effector-live-view-img"
                class:is-front=move || front_slot.get() == slot
                src=move || slot_urls[slot].get()
                alt=move || if front_slot.get() == slot { "Live camera view" } else { "" }
                on:load=move |_| {
                    frame_failed.set(false);
                    front_slot.set(slot);
                    load_next(1 - slot, NEXT_FRAME_DELAY_MS);
                }
                on:error=move |_| {
                    frame_failed.set(true);
                    retry(slot, RETRY_AFTER_ERROR_DELAY_MS);
                }
            />
        }
    });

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
            <div class="effector-live-view-frame">{frame_slots.into_iter().collect_view()}</div>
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

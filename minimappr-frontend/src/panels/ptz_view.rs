use crate::api::{center_ptz_node, ptz_has_manual_controls, snapshot_ptz_node};
use crate::camera_movements::use_camera_movements;
use crate::panels::ptz_controls::{camera_is_answering, PtzAngleReadout, PtzFollowState, PtzMoveControls};
use gloo_timers::callback::{Interval, Timeout};
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;

/// Pause between one frame arriving and the next request.
const NEXT_FRAME_DELAY_MS: u32 = 100;
/// A picture that does not come must not keep its connection. The server's own limit is shorter.
const FRAME_TIMEOUT_MS: u32 = 20_000;
/// In the strip of moving cameras.
const CENTERING_TEXT: &str = "Center a point of the picture";
/// Slower while the camera is not answering.
const RETRY_AFTER_ERROR_DELAY_MS: u32 = 3_000;

/// Where in the picture a click landed, as fractions from its top left corner.
/// The picture is letterboxed inside its element (`object-fit: contain`).
fn picture_fractions(ev: &leptos::ev::MouseEvent) -> Option<(f64, f64)> {
    let image = ev.target()?.dyn_into::<web_sys::HtmlImageElement>().ok()?;
    contained_fractions(
        (f64::from(ev.offset_x()), f64::from(ev.offset_y())),
        (f64::from(image.client_width()), f64::from(image.client_height())),
        (f64::from(image.natural_width()), f64::from(image.natural_height())),
    )
}

fn contained_fractions(point: (f64, f64), element: (f64, f64), picture: (f64, f64)) -> Option<(f64, f64)> {
    if picture.0 <= 0.0 || picture.1 <= 0.0 {
        return None;
    }
    let scale = (element.0 / picture.0).min(element.1 / picture.1);
    let along = |point: f64, element: f64, picture: f64| {
        0.5 + (point - element / 2.0) / (picture * scale)
    };
    let x = along(point.0, element.0, picture.0);
    let y = along(point.1, element.1, picture.1);
    ((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)).then_some((x, y))
}

/// Snapshot-refresh live view for a PTZ-capable node, plus a "Capture still"
/// button that persists + links an evidence artifact. Cameras that support it
/// also get move buttons, Stop, and click-the-picture to center.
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
    // Asks again for a picture that does not come; a new address ends the request before it.
    let late_frame_check: StoredValue<Option<Interval>, LocalStorage> = StoredValue::new_local(None);
    let expect_frame_in_slot = {
        let next_frame_url = next_frame_url.clone();
        move |slot: usize| {
            let next_frame_url = next_frame_url.clone();
            late_frame_check.set_value(Some(Interval::new(FRAME_TIMEOUT_MS, move || {
                frame_failed.set(true);
                slot_urls[slot].set(Some(next_frame_url()));
            })));
        }
    };
    expect_frame_in_slot(0);
    let load_frame_into_slot = move |slot: usize, delay_ms: u32| {
        let next_frame_url = next_frame_url.clone();
        let expect_frame_in_slot = expect_frame_in_slot.clone();
        late_frame_check.set_value(None);
        pending_refresh.set_value(Some(Timeout::new(delay_ms, move || {
            slot_urls[slot].set(Some(next_frame_url()));
            expect_frame_in_slot(slot);
        })));
    };
    // Dropping a gloo Timeout cancels it.
    on_cleanup(move || {
        pending_refresh.try_set_value(None);
        late_frame_check.try_set_value(None);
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

    let manual_controls = RwSignal::new(false);
    let move_message: RwSignal<Option<String>> = RwSignal::new(None);
    {
        let node_id = node_id.clone();
        let answering = camera_is_answering(node_id.clone());
        Effect::new(move |_| {
            answering.track();
            if manual_controls.get_untracked() {
                return;
            }
            let node_id = node_id.clone();
            spawn_local(async move {
                if ptz_has_manual_controls(&node_id).await {
                    manual_controls.try_set(true);
                }
            });
        });
    }
    let cameras = use_camera_movements();
    let click_count = StoredValue::new(0_u32);
    let center_on_click = {
        let node_id = node_id.clone();
        move |ev: leptos::ev::MouseEvent| {
            if !manual_controls.get_untracked() {
                return;
            }
            let Some((x, y)) = picture_fractions(&ev) else {
                return;
            };
            let node_id = node_id.clone();
            move_message.set(Some("Centering…".to_string()));
            click_count.update_value(|count| *count = count.wrapping_add(1));
            let click = click_count.get_value();
            // A click replaces the one before it, whose answer must not speak for the newer one.
            // None: this view is gone.
            let is_last_click = move || click_count.try_get_value().map(|count| count == click);
            spawn_local(async move {
                let tell = move |reason| match is_last_click() {
                    Some(true) => move_message.try_set(Some(reason)).is_none(),
                    Some(false) => true,
                    None => false,
                };
                let request = center_ptz_node(&node_id, x, y);
                let has_arrived = cameras.request_move(&node_id, CENTERING_TEXT, request, tell).await;
                if has_arrived && is_last_click() == Some(true) {
                    move_message.try_set(None);
                }
            });
        }
    };
    let controls_node_id = node_id.clone();
    let followed_node_id = node_id.clone();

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
                <PtzAngleReadout node_id=node_id.clone() />
                {on_close.map(|on_close| view! {
                    <button class="btn-sm" title="Close live view" on:click=move |_| on_close.run(())>
                        "✕"
                    </button>
                })}
            </div>
            <div
                class="effector-live-view-frame"
                class:is-clickable=move || manual_controls.get()
                title=move || if manual_controls.get() { "Click a point to center the camera on it" } else { "" }
                on:click=center_on_click
            >{frame_slots.into_iter().collect_view()}</div>
            {move || frame_failed.get().then(|| view! {
                <span class="daily-error" role="status">"No picture from the camera. Retrying."</span>
            })}
            <PtzFollowState node_id=followed_node_id />
            {move || manual_controls.get().then(|| view! {
                <PtzMoveControls node_id=controls_node_id.clone() message=move_message />
            })}
            {move || move_message.get().map(|text| view! {
                <span class="muted" role="status">{text}</span>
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

#[cfg(test)]
mod tests {
    use super::contained_fractions;

    #[test]
    fn clicks_map_to_the_picture_inside_its_letterbox() {
        // A 4:3 picture in a 16:9 element has bars left and right.
        let (element, picture) = ((160.0, 90.0), (400.0, 300.0));
        assert_eq!(contained_fractions((80.0, 45.0), element, picture), Some((0.5, 0.5)));
        assert_eq!(contained_fractions((20.0, 0.0), element, picture), Some((0.0, 0.0)));
        assert_eq!(contained_fractions((5.0, 45.0), element, picture), None);
        assert_eq!(contained_fractions((5.0, 45.0), element, (0.0, 0.0)), None);
    }
}

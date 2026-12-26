//! Hold-to-move buttons, Stop and the live angle readout for a PTZ camera.

use crate::api::{move_ptz_node, stop_ptz_node};
use crate::state::AppState;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;

/// While a button is held its move is renewed this often. The server stops the
/// camera 0.9 s after the last renewal, so a closed page or lost network stops it.
const HOLD_RENEWAL_MS: u32 = 300;

const MOVE_BUTTONS: [(&str, &str, &str, &str); 6] = [
    ("Up", "Look up", "keyboard_arrow_up", "up"),
    ("Left", "Turn left", "keyboard_arrow_left", "left"),
    ("Right", "Turn right", "keyboard_arrow_right", "right"),
    ("Down", "Look down", "keyboard_arrow_down", "down"),
    ("ZoomInc", "Zoom in", "zoom_in", "zoom-in"),
    ("ZoomDec", "Zoom out", "zoom_out", "zoom-out"),
];

/// True while the camera answers. Views ask again what a camera supports when this turns true:
/// nothing is known about one that was not connected when the page opened.
pub fn camera_is_answering(node_id: String) -> Memo<bool> {
    let state = use_context::<AppState>().expect("AppState");
    Memo::new(move |_| {
        state.ptz_nodes.with(|nodes| {
            nodes
                .iter()
                .find(|node| node.node_id == node_id)
                .and_then(|node| node.ptz_status.as_ref())
                .is_some_and(|status| !matches!(status.state.as_str(), "offline" | "error"))
        })
    })
}

/// The press being held, identified so a late request cannot restart it.
#[derive(Clone, Copy)]
struct HeldMove {
    /// The button's direction and the id of this press.
    pressed: StoredValue<Option<(&'static str, String)>>,
    message: RwSignal<Option<String>>,
}

impl HeldMove {
    fn is_held(&self, hold_id: &str) -> bool {
        self.pressed
            .try_with_value(|pressed| pressed.as_ref().is_some_and(|(_, id)| id == hold_id))
            .unwrap_or(false)
    }

    fn press(self, node_id: String, direction: &'static str, speed: String) {
        let hold_id = format!("{:.0}-{:.0}", js_sys::Date::now(), js_sys::Math::random() * 1e9);
        self.release(node_id.clone());
        self.pressed.set_value(Some((direction, hold_id.clone())));
        self.message.set(None);
        spawn_local(async move {
            while self.is_held(&hold_id) {
                if let Err(reason) = move_ptz_node(&node_id, direction, &speed, &hold_id).await {
                    // After a release, "the move ended" is expected.
                    if self.is_held(&hold_id) {
                        self.pressed.set_value(None);
                        self.message.set(Some(reason));
                    }
                    return;
                }
                TimeoutFuture::new(HOLD_RENEWAL_MS).await;
            }
        });
    }

    fn release(self, node_id: String) {
        let Some((_, hold_id)) = self.pressed.try_update_value(Option::take).flatten() else {
            return;
        };
        spawn_local(async move {
            if let Err(reason) = stop_ptz_node(&node_id, Some(&hold_id)).await {
                self.message.try_set(Some(reason));
            }
        });
    }

    /// Release only this button's press. Pressing a button takes the focus from the one
    /// used before, and that one's late `blur` must not end the new move.
    fn release_button(self, node_id: String, direction: &'static str) {
        let is_this_button = self
            .pressed
            .try_with_value(|pressed| pressed.as_ref().is_some_and(|(held, _)| *held == direction))
            .unwrap_or(false);
        if is_this_button {
            self.release(node_id);
        }
    }
}

#[component]
pub fn PtzMoveControls(node_id: String, message: RwSignal<Option<String>>) -> impl IntoView {
    let held = HeldMove { pressed: StoredValue::new(None), message };
    let speed = RwSignal::new("normal".to_string());
    let node_id = StoredValue::new(node_id);
    on_cleanup(move || {
        if let Some(id) = node_id.try_get_value() {
            held.release(id);
        }
    });

    let stop_now = move || {
        held.pressed.set_value(None);
        message.set(None);
        spawn_local(async move {
            if let Err(reason) = stop_ptz_node(&node_id.get_value(), None).await {
                message.try_set(Some(format!("Stop failed: {reason}")));
            }
        });
    };

    let move_buttons = MOVE_BUTTONS.map(|(direction, label, icon, area)| {
        let press = move || held.press(node_id.get_value(), direction, speed.get_untracked());
        let release = move || held.release_button(node_id.get_value(), direction);
        view! {
            <button
                type="button"
                class="btn-sm ptz-pad-button"
                style=format!("grid-area:{area}")
                title=format!("{label} (hold)")
                aria-label=label
                on:pointerdown=move |ev| {
                    if ev.button() != 0 { return; }
                    // Keeps the release when the pointer slides off the button.
                    if let Some(button) = ev.current_target().and_then(|t| t.dyn_into::<web_sys::Element>().ok()) {
                        let _ = button.set_pointer_capture(ev.pointer_id());
                    }
                    press();
                }
                on:pointerup=move |_| release()
                on:pointercancel=move |_| release()
                on:lostpointercapture=move |_| release()
                on:keydown=move |ev| {
                    if matches!(ev.key().as_str(), " " | "Enter") {
                        ev.prevent_default();
                        if !ev.repeat() { press(); }
                    }
                }
                on:keyup=move |_| release()
                on:blur=move |_| release()
                on:contextmenu=move |ev| ev.prevent_default()
            >
                <span class="material-symbols-rounded" aria-hidden="true">{icon}</span>
            </button>
        }
    });

    view! {
        <div class="ptz-controls">
            <div class="ptz-pad" role="group" aria-label="Move camera">
                {move_buttons.into_iter().collect_view()}
                <button
                    type="button"
                    class="btn-sm ptz-stop-button"
                    title="Stop the camera now"
                    // On press, not on release: a click would come a tenth of a second later.
                    on:pointerdown=move |_| stop_now()
                    on:keydown=move |ev| {
                        if matches!(ev.key().as_str(), " " | "Enter") { stop_now(); }
                    }
                    // Screen readers and voice control send only a click. A second Stop does no harm.
                    on:click=move |_| stop_now()
                >
                    "Stop"
                </button>
            </div>
            <label class="node-inline-field">
                "Speed"
                <select prop:value=move || speed.get() on:change=move |ev| speed.set(event_target_value(&ev))>
                    <option value="slow">"Slow"</option>
                    <option value="normal" selected=true>"Normal"</option>
                    <option value="fast">"Fast"</option>
                </select>
            </label>
        </div>
    }
}

/// Where the camera points now, from the live status events.
#[component]
pub fn PtzAngleReadout(node_id: String) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let readout = Memo::new(move |_| {
        state.ptz_nodes.with(|nodes| {
            let status = nodes.iter().find(|node| node.node_id == node_id)?.ptz_status.as_ref()?;
            let angles = match (status.bearing_deg, status.elevation_deg) {
                (Some(bearing), Some(elevation)) => format!("bearing {bearing:.1}° · elevation {elevation:.1}°"),
                _ => format!("pan {:.1}° · tilt {:.1}°", status.pan_deg?, status.tilt_deg?),
            };
            let zoom = status.zoom.map(|zoom| format!(" · {zoom:.1}×")).unwrap_or_default();
            let moving = if status.state == "slewing" { " · moving" } else { "" };
            Some(format!("{angles}{zoom}{moving}"))
        })
    });
    view! {
        <span
            class="muted ptz-angle-readout"
            title="Until the camera is calibrated, pan counts from the camera's own zero, not from north"
        >
            {move || readout.get().unwrap_or_else(|| "angle unknown".to_string())}
        </span>
    }
}

//! Hold-to-move buttons, Stop and the live angle readout for a PTZ camera.

use crate::node_health::camera_state_is_an_answer;
use crate::api::move_ptz_node;
use crate::shown_time::local_clock_text;
use crate::camera_movements::{use_camera_movements, CameraMovements, StopCameraButton, StopState};
use crate::ptz_messages::describe_ptz_failure;
use crate::state::{AppState, PtzFollowData};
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
                .is_some_and(|status| camera_state_is_an_answer(&status.state))
        })
    })
}

/// The press being held, identified so a late request cannot restart it.
#[derive(Clone, Copy)]
struct HeldMove {
    /// The button's direction and the id of this press.
    pressed: StoredValue<Option<(&'static str, String)>>,
    /// The press that was let go last. Its answer may still tell that the camera did not move.
    let_go: StoredValue<Option<String>>,
    message: RwSignal<Option<String>>,
    cameras: CameraMovements,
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
        self.let_go.set_value(None);
        self.message.set(None);
        spawn_local(async move {
            let mut is_started = false;
            while self.is_held(&hold_id) {
                let request = move_ptz_node(&node_id, direction, &speed, &hold_id);
                let is_first = !is_started;
                let answer = if is_started {
                    request.await
                } else {
                    self.cameras.start_held_move(&node_id, &hold_id, || self.is_held(&hold_id), request).await
                };
                is_started = true;
                if let Err(reason) = answer {
                    if self.is_held(&hold_id) {
                        self.pressed.set_value(None);
                        self.message.set(Some(reason));
                    } else if is_first && self.was_let_go_last(&hold_id) {
                        self.message.set(Some(format!("Not moved. {reason}")));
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
        self.cameras.release_held_move(&node_id, &hold_id);
        self.let_go.set_value(Some(hold_id));
    }

    fn was_let_go_last(&self, hold_id: &str) -> bool {
        self.let_go.try_with_value(|let_go| let_go.as_deref() == Some(hold_id)).unwrap_or(false)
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
    let cameras = use_camera_movements();
    let held = HeldMove { pressed: StoredValue::new(None), let_go: StoredValue::new(None), message, cameras };
    let stop_state = cameras.stop_state(&node_id);
    let stopped_camera_id = node_id.clone();
    let speed = RwSignal::new("normal".to_string());
    let node_id = StoredValue::new(node_id);
    on_cleanup(move || {
        if let Some(id) = node_id.try_get_value() {
            held.release(id);
        }
    });

    // Stop also ends the hold here, or its next renewal would start the camera again.
    let forget_hold = move || {
        held.pressed.set_value(None);
        held.let_go.set_value(None);
        message.set(None);
    };

    let move_buttons = MOVE_BUTTONS.map(|(direction, label, icon, area)| {
        let press = move || held.press(node_id.get_value(), direction, speed.get_untracked());
        // A button that is removed while it has the focus or the pointer still gets `blur` or
        // `lostpointercapture`, after this view's state is gone; `on_cleanup` has let go by then.
        let release = move || {
            if let Some(id) = node_id.try_get_value() {
                held.release_button(id, direction);
            }
        };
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
                <StopCameraButton
                    camera_id=stopped_camera_id.clone()
                    camera_name=stopped_camera_id
                    text="Stop"
                    on_press=Callback::new(move |()| forget_hold())
                />
            </div>
            {move || stop_state.get().filter(|stop| matches!(stop, StopState::NotConfirmed { .. } | StopState::Superseded)).map(|stop| view! {
                <span class="daily-error" role="alert">{stop.text()}</span>
            })}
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

fn follow_state_text(follow: &PtzFollowData, time_text: impl Fn(i64) -> String) -> String {
    let what = follow.label.as_deref().unwrap_or("a sound");
    if follow.active {
        let until = follow.until_ns.map(|ns| format!(", until {} at the latest", time_text(ns))).unwrap_or_default();
        return format!("Following {what}{until}.");
    }
    let ended = follow.ended_ns.map(|ns| format!(" at {}", time_text(ns))).unwrap_or_default();
    let reason = follow
        .ended_reason_text
        .clone()
        .or_else(|| follow.ended_reason.as_deref().map(describe_ptz_failure))
        .unwrap_or_else(|| "The server gave no reason.".to_string());
    format!("Follow of {what} ended{ended}. {reason}")
}

/// Whom the camera follows, with Stop, or why it does not any more. Nothing when it never did.
#[component]
pub fn PtzFollowState(node_id: String) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let followed_node_id = node_id.clone();
    let follow = Memo::new(move |_| {
        state.ptz_nodes.with(|nodes| {
            nodes.iter().find(|node| node.node_id == followed_node_id)?.ptz_status.as_ref()?.follow.clone()
        })
    });
    // Apart from the text, so that Stop stays the same button while the status changes.
    let is_following = Memo::new(move |_| follow.with(|follow| follow.as_ref().is_some_and(|follow| follow.active)));
    view! {
        <Show when=move || follow.with(Option::is_some)>
            <div class="ptz-follow-state">
                <span role="status">
                    {move || follow.with(|follow| follow.as_ref().map(|follow| follow_state_text(follow, local_clock_text)))}
                </span>
                {
                    let node_id = node_id.clone();
                    move || is_following.get().then(|| view! {
                        <StopCameraButton camera_id=node_id.clone() camera_name=node_id.clone() text="Stop following" />
                    })
                }
            </div>
        </Show>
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ended_follow_has_its_reason_in_words() {
        let mut follow =
            PtzFollowData { active: true, label: Some("Coyote".into()), until_ns: Some(7), ..Default::default() };
        let text = |follow: &PtzFollowData| follow_state_text(follow, |ns| format!("time {ns}"));
        assert_eq!(text(&follow), "Following Coyote, until time 7 at the latest.");
        follow.active = false;
        follow.ended_ns = Some(5);
        assert_eq!(text(&follow), "Follow of Coyote ended at time 5. The server gave no reason.");
        follow.ended_reason = Some("interlock:no_go_zone".into());
        assert_eq!(text(&follow), "Follow of Coyote ended at time 5. That point is in a no-go zone.");
        follow.ended_reason_text = Some("The camera was stopped.".into());
        assert_eq!(text(&follow), "Follow of Coyote ended at time 5. The camera was stopped.");
    }
}

//! One line per camera that turns, or may turn, with its Stop.

use super::follow::show_running_follows;
use super::known_cameras::missing_list_reason;
use super::stopping::use_camera_movements;
use crate::api::refresh_nodes;
use crate::state::AppState;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// Mounted once, outside the pages.
#[component]
pub fn CameraStrip() -> impl IntoView {
    let movements = use_camera_movements();
    show_running_follows(movements);
    movements.known_cameras.follow_the_list_of_devices();
    let missing_list = missing_list_reason();
    let lines = movements.lines(Memo::new(move |_| missing_list.with(Option::is_some)));
    view! {
        <Show when=move || missing_list.with(Option::is_some) || lines.with(|lines| !lines.is_empty())>
            <section class="camera-strip" aria-label="Moving cameras">
                {move || missing_list.get().map(|reason| view! { <MissingListNotice reason /> })}
                <For
                    each=move || lines.get()
                    key=|line| line.camera_id.clone()
                    // Only the texts change below, so that Stop keeps the focus.
                    children=move |line| {
                        let camera_id = line.camera_id.clone();
                        let current = Memo::new(move |previous: Option<&super::board::CameraLine>| {
                            lines
                                .with(|lines| lines.iter().find(|shown| shown.camera_id == camera_id).cloned())
                                .or_else(|| previous.cloned())
                                .unwrap_or_else(|| line.clone())
                        });
                        let (camera_id, camera_name) =
                            current.with_untracked(|line| (line.camera_id.clone(), line.camera_name.clone()));
                        view! {
                            <div class="camera-strip-line">
                                <div class="camera-strip-text" role="status">
                                    <strong>{camera_name.clone()}</strong>
                                    {move || current.with(|line| line.movement_texts.clone()).into_iter().map(|text| view! {
                                        <span>{text}</span>
                                    }).collect_view()}
                                    {move || current.with(|line| line.stop.clone()).map(|stop| view! {
                                        <span class="camera-strip-stop-state">{stop.text()}</span>
                                    })}
                                </div>
                                <StopCameraButton camera_id text=format!("Stop {camera_name}") camera_name />
                            </div>
                        }
                    }
                />
            </section>
        </Show>
    }
}

#[component]
fn MissingListNotice(reason: String) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let try_again = move |_| {
        let state = state.clone();
        spawn_local(async move { refresh_nodes(&state).await });
    };
    view! {
        <div class="camera-strip-line">
            <div class="camera-strip-text" role="status">
                <strong>"It is not known whether a camera moves"</strong>
                <span>{format!("The list of devices was not loaded: {reason}.")}</span>
            </div>
            <button type="button" class="btn-sm" on:click=try_again>"Try again"</button>
        </div>
    }
}

/// `on_press` runs before the Stop is sent.
#[component]
pub fn StopCameraButton(
    camera_id: String,
    camera_name: String,
    #[prop(into)] text: String,
    #[prop(optional, into)] on_press: Option<Callback<()>>,
) -> impl IntoView {
    let movements = use_camera_movements();
    let camera = StoredValue::new((camera_id, camera_name));
    let is_pointer_press = StoredValue::new(false);
    let stop_now = move || {
        if let Some(on_press) = on_press {
            on_press.run(());
        }
        camera.with_value(|(id, name)| movements.stop(id, name));
    };
    view! {
        <button
            type="button"
            class="btn-sm ptz-stop-button"
            title="Stop the camera now"
            // On press, not on release: a click would come a tenth of a second later.
            on:pointerdown=move |_| {
                is_pointer_press.set_value(true);
                stop_now();
            }
            on:pointercancel=move |_| is_pointer_press.set_value(false)
            on:keydown=move |event| {
                if matches!(event.key().as_str(), " " | "Enter") {
                    event.prevent_default(); // No click as well.
                    if !event.repeat() {
                        stop_now();
                    }
                }
            }
            // Some browsers make the click of the space bar here.
            on:keyup=move |event| {
                if event.key() == " " {
                    event.prevent_default();
                }
            }
            // Screen readers and voice control send only a click. In doubt it is a Stop: only the
            // click of a pointer (`detail` counts its presses) that has just sent one is left out.
            on:click=move |event| {
                let is_end_of_press = is_pointer_press.try_update_value(std::mem::take).unwrap_or(false);
                if !(is_end_of_press && event.detail() > 0) {
                    stop_now();
                }
            }
        >
            {text}
        </button>
    }
}

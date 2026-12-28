//! One line per camera that turns, or may turn, with its Stop.

use super::board::CameraLine;
use super::follow::show_running_follows;
use super::known_cameras::missing_list_reason;
use super::stopping::use_camera_movements;
use crate::api::refresh_nodes;
use crate::state::AppState;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// With more lines than this some of them can lie below the edge of the strip, so one button that is
/// always in view stops them all. In a low window it is there from two on (`page-audio.css`).
const MAX_LINES_WITHOUT_STOP_ALL: usize = 4;
/// A phone shows only the Stop buttons, side by side, and has room for more of them (`phone-strips.css`).
const MAX_BUTTONS_IN_VIEW_ON_A_PHONE: usize = 6;
/// Up to so many a tall phone shows as whole lines, with what each camera does.
const MAX_WHOLE_LINES_ON_A_PHONE: usize = 2;

/// Mounted once, outside the pages.
#[component]
pub fn CameraStrip() -> impl IntoView {
    let movements = use_camera_movements();
    show_running_follows(movements);
    movements.known_cameras.follow_the_list_of_devices();
    let missing_list = missing_list_reason();
    let lines = movements.lines(Memo::new(move |_| missing_list.with(Option::is_some)));
    let line_count = Memo::new(move |_| lines.with(Vec::len));
    let stop_all = Callback::new(move |()| {
        for line in lines.get_untracked().iter().filter(|line| !line.has_only_a_refusal()) {
            movements.stop_with_all(&line.camera_id, &line.camera_name);
        }
    });
    let stoppable_count = Memo::new(move |_| lines.with(|lines| lines.iter().filter(|line| !line.has_only_a_refusal()).count()));
    let has_stop_all = Memo::new(move |_| stoppable_count.get() > 1);
    view! {
        <Show when=move || missing_list.with(Option::is_some) || lines.with(|lines| !lines.is_empty())>
            <section
                class="camera-strip"
                class:has-whole-lines=move || line_count.get() <= MAX_WHOLE_LINES_ON_A_PHONE
                class:has-many-lines=move || { line_count.get() > MAX_LINES_WITHOUT_STOP_ALL }
                class:has-hidden-lines=move || { line_count.get() > MAX_BUTTONS_IN_VIEW_ON_A_PHONE }
                aria-label="Moving cameras"
            >
                <Show when=move || has_stop_all.get()>
                    <div class="camera-strip-all">
                        <StopButton
                            on_press=stop_all
                            title="Stop all cameras now"
                            text=Signal::derive(move || format!("Stop all {} cameras", stoppable_count.get()))
                        />
                    </div>
                </Show>
                {move || missing_list.get().map(|reason| view! { <MissingListNotice reason /> })}
                <div class="camera-strip-lines">
                    <For
                        each=move || lines.get()
                        key=|line| line.camera_id.clone()
                        // Only the texts change below, so that Stop keeps the focus.
                        children=move |line| {
                            let camera_id = line.camera_id.clone();
                            let current = Memo::new(move |previous: Option<&CameraLine>| {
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
                                        {move || current.with(|line| line.refusal.clone()).map(|refusal| view! {
                                            <span class="camera-strip-stop-state">{refusal.text}</span>
                                        })}
                                        {move || current.with(|line| line.stop.clone()).map(|stop| view! {
                                            <span class="camera-strip-stop-state">{stop.text()}</span>
                                        })}
                                    </div>
                                    <StopCameraButton camera_id text=format!("Stop {camera_name}") camera_name />
                                    // Where only the button shows. Screen readers have the whole text above.
                                    <span class="camera-strip-short-state" aria-hidden="true">
                                        {move || current.with(CameraLine::short_text)}
                                    </span>
                                </div>
                            }
                        }
                    />
                </div>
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
        <div class="camera-strip-line camera-strip-notice">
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
    let stop_now = Callback::new(move |()| {
        if let Some(on_press) = on_press {
            on_press.run(());
        }
        camera.with_value(|(id, name)| movements.stop(id, name));
    });
    view! { <StopButton on_press=stop_now title="Stop the camera now" text /> }
}

/// Tells of a press once, whatever makes it, and as early as it can be known.
#[component]
fn StopButton(on_press: Callback<()>, title: &'static str, #[prop(into)] text: Signal<String>) -> impl IntoView {
    let is_pointer_press = StoredValue::new(false);
    let stop_now = move || on_press.run(());
    view! {
        <button
            type="button"
            class="btn-sm ptz-stop-button"
            title=title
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

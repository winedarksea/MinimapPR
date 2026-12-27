//! The one player of the page. Every Play button uses it (`PlayClipButton`), and an audio
//! element with controls of its own, as in the review view, takes turns with it.

use super::clip_failure::{find_clip_failure, ClipFailure};
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos_router::hooks::use_location;
use std::cell::RefCell;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::HtmlAudioElement;

const NOT_ALLOWED_ERROR: &str = "NotAllowedError";

#[derive(Clone, Debug, PartialEq, Eq)]
enum ClipPhase {
    Loading,
    Playing,
    Failed(ClipFailure),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PlayerClip {
    url: String,
    name: String,
    phase: ClipPhase,
}

#[derive(Clone, Copy)]
pub struct SharedPlayer {
    clip: RwSignal<Option<PlayerClip>>,
    element: NodeRef<leptos::html::Audio>,
    /// Counts starts and stops, so that a late answer about an earlier clip is dropped.
    turn: StoredValue<u32>,
}

/// Call once in the app; views get it with `use_shared_player`.
pub fn provide_shared_player() {
    provide_context(SharedPlayer {
        clip: RwSignal::new(None),
        element: NodeRef::new(),
        turn: StoredValue::new(0),
    });
}

/// In a component body, not in an event handler: there is no context there.
pub fn use_shared_player() -> SharedPlayer {
    use_context::<SharedPlayer>().expect("SharedPlayer")
}

impl SharedPlayer {
    fn next_turn(self) -> u32 {
        self.turn.update_value(|turn| *turn = turn.wrapping_add(1));
        self.turn.get_value()
    }

    /// `name`: what is heard, for people.
    pub fn play(self, url: String, name: String) {
        let Some(element) = self.element.get_untracked() else { return };
        let turn = self.next_turn();
        element.set_src(&url);
        self.clip.set(Some(PlayerClip { url, name, phase: ClipPhase::Loading }));
        let Ok(started) = element.play() else { return };
        spawn_local(async move {
            // The element's own `error` event tells of a clip that does not load.
            if let Err(error) = JsFuture::from(started).await {
                if error.dyn_ref::<js_sys::Error>().is_some_and(|error| error.name() == NOT_ALLOWED_ERROR) {
                    self.fail(turn, ClipFailure::BlockedByBrowser);
                }
            }
        });
    }

    pub fn stop(self) {
        self.next_turn();
        self.clip.set(None);
        if let Some(element) = self.element.get_untracked() {
            let _ = element.pause();
            // Ends the download as well.
            let _ = element.remove_attribute("src");
            element.load();
        }
    }

    /// Loading or sounding now.
    pub fn is_busy_with(self, url: &str) -> bool {
        self.clip.with(|clip| {
            clip.as_ref().is_some_and(|clip| clip.url == url && !matches!(clip.phase, ClipPhase::Failed(_)))
        })
    }

    fn fail(self, turn: u32, failure: ClipFailure) {
        if self.turn.get_value() == turn {
            self.set_phase(ClipPhase::Failed(failure));
        }
    }

    fn set_phase(self, phase: ClipPhase) {
        self.clip.update(|clip| {
            if let Some(clip) = clip {
                clip.phase = phase;
            }
        });
    }

    fn explain_error(self) {
        let Some(url) = self.clip.with_untracked(|clip| clip.as_ref().map(|clip| clip.url.clone())) else { return };
        let turn = self.turn.get_value();
        spawn_local(async move {
            let failure = find_clip_failure(&url).await.unwrap_or_else(|| ClipFailure::LoadFailed {
                reason: "it arrived, but the browser could not play it".to_string(),
            });
            self.fail(turn, failure);
        });
    }

    /// At the end, or when another element or the keyboard's media key paused it.
    fn after_pause(self) {
        // A clip that failed pauses too; its `error` event says why.
        let is_silent = self.element.get_untracked().is_some_and(|element| element.paused() && !has_media_error(&element));
        let was_playing = self
            .clip
            .with_untracked(|clip| clip.as_ref().is_some_and(|clip| !matches!(clip.phase, ClipPhase::Failed(_))));
        if is_silent && was_playing {
            self.stop();
        }
    }
}

fn has_media_error(element: &HtmlAudioElement) -> bool {
    js_sys::Reflect::get(element, &JsValue::from_str("error")).is_ok_and(|error| !error.is_null_or_undefined())
}

thread_local! {
    static LAST_STARTED: RefCell<Option<HtmlAudioElement>> = const { RefCell::new(None) };
}

/// Any audio element that starts pauses the one before it, whichever view it belongs to.
fn let_one_audio_element_sound_at_a_time() {
    let on_play = Closure::<dyn FnMut(web_sys::Event)>::new(|event: web_sys::Event| {
        let Some(started) = event.target().and_then(|target| target.dyn_into::<HtmlAudioElement>().ok()) else { return };
        let previous = LAST_STARTED.replace(Some(started.clone()));
        if let Some(previous) = previous.filter(|previous| JsValue::from(previous) != JsValue::from(&started)) {
            let _ = previous.pause();
        }
    });
    // Media events do not bubble, but the document sees them on the way down.
    if let Some(document) = web_sys::window().and_then(|window| window.document()) {
        let _ = document.add_event_listener_with_callback_and_bool("play", on_play.as_ref().unchecked_ref(), true);
    }
    // For as long as the page lives.
    on_play.forget();
}

/// What is playing, with Stop, or why it does not play. Mounted once, inside the router.
#[component]
pub fn SharedPlayerBar() -> impl IntoView {
    let player = use_shared_player();
    let clip = player.clip;
    let_one_audio_element_sound_at_a_time();

    let pathname = use_location().pathname;
    Effect::new(move |previous_pathname: Option<String>| {
        let current_pathname = pathname.get();
        if previous_pathname.is_some_and(|previous| previous != current_pathname) {
            player.stop();
        }
        current_pathname
    });

    let is_shown = Memo::new(move |_| clip.with(Option::is_some));
    let failure = Memo::new(move |_| {
        clip.with(|clip| match clip.as_ref()?.phase {
            ClipPhase::Failed(ref failure) => Some(failure.text()),
            _ => None,
        })
    });
    let text = move || {
        clip.with(|clip| clip.as_ref().map(|clip| match &clip.phase {
            ClipPhase::Loading => format!("Loading: {}", clip.name),
            ClipPhase::Playing => format!("Playing: {}", clip.name),
            ClipPhase::Failed(failure) => format!("{} ({})", failure.text(), clip.name),
        }))
    };

    view! {
        // Always there, so that a screen reader is told of what appears in it.
        <div class="shared-player-place" role="status">
            <Show when=move || is_shown.get()>
                <section class="shared-player" class:shared-player-failed=move || failure.with(Option::is_some) aria-label="Player">
                    <span class="shared-player-text">{text}</span>
                    <button type="button" class="btn-sm" on:click=move |_| player.stop()>
                        {move || if failure.with(Option::is_some) { "Close" } else { "Stop" }}
                    </button>
                </section>
            </Show>
        </div>
        <audio
            node_ref=player.element
            on:playing=move |_| player.set_phase(ClipPhase::Playing)
            on:pause=move |_| player.after_pause()
            on:error=move |_| player.explain_error()
        />
    }
}

/// Plays the clip, or stops it while it plays.
#[component]
pub fn PlayClipButton(url: String, #[prop(into)] name: Signal<String>, title: &'static str) -> impl IntoView {
    let player = use_shared_player();
    let is_playing = {
        let url = url.clone();
        Memo::new(move |_| player.is_busy_with(&url))
    };
    view! {
        <button
            type="button"
            class="play-btn"
            title=move || if is_playing.get() { "Stop" } else { title }
            aria-label=move || format!("{} {}", if is_playing.get() { "Stop" } else { "Play" }, name.get())
            on:click=move |_| {
                if is_playing.get_untracked() {
                    player.stop();
                } else {
                    player.play(url.clone(), name.get_untracked());
                }
            }
        >
            {move || if is_playing.get() { "■" } else { "▶" }}
        </button>
    }
}

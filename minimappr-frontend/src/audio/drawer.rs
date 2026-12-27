use crate::audio::drawer_focus::DrawerFocus;
use crate::audio::drawer_history::close_with_browser_back;
use crate::audio::detection_analysis::DetectionAudioAnalysisView;
use crate::state::{AppState, CopItemKind, CopSelection};
use leptos::prelude::*;
use leptos_router::hooks::use_location;

#[component]
pub fn AudioAnalysisDrawer() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let is_open = state.audio_drawer_open;
    let selected_detection_id = state.audio_drawer_detection_id;
    let selected_track_id = state.audio_drawer_track_id;

    let close_drawer = move || {
        is_open.set(false);
    };

    close_with_browser_back(is_open);

    // The drawer lies over the page it was opened from. Expand leads to another page, which may
    // show the same detection: left open, there would be two forms for it.
    let pathname = use_location().pathname;
    Effect::new(move |previous_pathname: Option<String>| {
        let current_pathname = pathname.get();
        if previous_pathname.is_some_and(|previous| previous != current_pathname) {
            close_drawer();
        }
        current_pathname
    });

    // Without the focus, Tab walks through the covered page first and Escape does nothing.
    let shown_item = Signal::derive(move || {
        let call = selected_detection_id.get().map(|id| CopSelection::new(CopItemKind::Detection, id));
        call.or_else(|| selected_track_id.get().map(|id| CopSelection::new(CopItemKind::Track, id)))
    });
    let focus = DrawerFocus::return_when_closed(is_open, shown_item);
    let panel = NodeRef::<leptos::html::Aside>::new();
    Effect::new(move |_| {
        if let Some(panel) = panel.get() {
            focus.move_into(&panel);
        }
    });

    view! {
        {move || {
            if !is_open.get() {
                return ().into_any();
            }

            let selected_id = selected_detection_id.get();
            let selected_track = selected_track_id.get();
            view! {
                <div class="audio-drawer-root" role="presentation">
                    <div class="audio-drawer-overlay" on:click=move |_| close_drawer()></div>
                    <aside
                        class="audio-drawer-panel"
                        role="dialog"
                        aria-label="Audio analysis drawer"
                        tabindex="0"
                        node_ref=panel
                        on:keydown=move |ev: web_sys::KeyboardEvent| {
                            if ev.key() == "Escape" {
                                close_drawer();
                            }
                        }
                    >
                        <div class="audio-drawer-topbar">
                            <h3>"Audio analysis"</h3>
                            <button class="btn-sm" on:click=move |_| close_drawer()>"Close"</button>
                        </div>
                        {if let Some(id) = selected_id {
                            view! {
                                <DetectionAudioAnalysisView
                                    detection_id=id
                                    show_expand_link=true
                                    container_class="audio-drawer-content".to_string()
                                    instance_prefix="drawer".to_string()
                                />
                            }.into_any()
                        } else if let Some(track_id) = selected_track {
                            let audio_url = format!(
                                "/api/v1/tracks/{}/audio",
                                js_sys::encode_uri_component(&track_id),
                            );
                            let download_url = format!("{audio_url}?download=true");
                            let title = state.tracks.with_untracked(|tracks| {
                                let track = tracks.iter().find(|track| track.track_id == track_id);
                                match track.and_then(|track| track.label.as_deref()) {
                                    Some(label) => format!("{label}, latest sound of the track"),
                                    None => "Latest sound of the track".to_string(),
                                }
                            });
                            view! {
                                <DetectionAudioAnalysisView
                                    detection_id=track_id
                                    show_expand_link=false
                                    container_class="audio-drawer-content".to_string()
                                    instance_prefix="drawer".to_string()
                                    audio_url_override=audio_url
                                    download_url_override=download_url
                                    load_detection_metadata=false
                                    analysis_title=title
                                />
                            }.into_any()
                        } else {
                            view! {
                                <div class="audio-drawer-empty muted">"No detection selected."</div>
                            }.into_any()
                        }}
                    </aside>
                </div>
            }.into_any()
        }}
    }
}

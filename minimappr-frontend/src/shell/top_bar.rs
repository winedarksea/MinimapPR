use crate::live_status::connection::connection_explanation;
use crate::prefs;
use crate::state::{AppState, WsStatus};
use leptos::prelude::*;
use leptos_router::components::A;
use leptos_router::hooks::use_location;

#[component]
pub fn TopBar() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let ws_status = state.ws_status;
    let theme = state.theme;
    let active_recording = state.active_recording;

    let pill_class = move || match ws_status.get() {
        WsStatus::Connecting => "ws-pill",
        WsStatus::Connected => "ws-pill connected",
        WsStatus::Reconnecting | WsStatus::Disconnected => "ws-pill reconnecting",
    };
    let pill_text = move || match ws_status.get() {
        WsStatus::Connecting => "Connecting…",
        // Not "live" and "offline": the numbers come from the polls, which fail or work on their own.
        WsStatus::Connected => "Connected",
        WsStatus::Reconnecting | WsStatus::Disconnected => "No live events",
    };

    // Periodic clock tick — MD3 top bar shows UTC + local, tabular-nums mono.
    let now_ms = RwSignal::new(js_sys::Date::now());
    leptos::task::spawn_local(async move {
        let mut stream = gloo_timers::future::IntervalStream::new(1_000);
        use futures::StreamExt;
        while stream.next().await.is_some() {
            now_ms.set(js_sys::Date::now());
        }
    });

    let clock_utc = move || format_hms_utc(now_ms.get());
    let clock_local = move || format_hms_local(now_ms.get());

    let on_theme_click = move |_| {
        let next = prefs::toggle_theme();
        theme.set(next);
    };
    let theme_icon = move || {
        if theme.get() == "light" {
            "dark_mode"
        } else {
            "light_mode"
        }
    };
    let theme_title = move || {
        if theme.get() == "light" {
            "Switch to dark theme"
        } else {
            "Switch to light theme"
        }
    };
    view! {
        <header class="topbar">
            <span class="topbar-brand">
                <img src="/logo.svg" alt="MinimapPR" width="120" height="24" />
                <span class="topbar-brand-tag">"COP"</span>
            </span>

            <nav class="topbar-nav" aria-label="Primary">
                <NavLink href="/cop"      label="Live map"   icon="radar" />
                <NavLink href="/review"   label="Review"     icon="rate_review" />
                <NavLink href="/analysis" label="Analysis"   icon="analytics" />
                <NavLink href="/audio"    label="Recordings" icon="graphic_eq" />
                <NavLink href="/settings" label="Settings"   icon="settings" />
            </nav>

            <span class="topbar-spacer"></span>

            <div class="topbar-tools">
                <span class=pill_class title=move || ws_status.with(connection_explanation)>{pill_text}</span>
                {move || active_recording.get().filter(|session| session.status.is_active()).map(|session| view! {
                    <A href="/audio/record" attr:class="topbar-rec-chip">
                        <span class="rec-dot"></span>
                        <span>{session.status.label()}</span>
                    </A>
                })}
                <div class="topbar-clock" aria-label="Clock">
                    <div class="utc">{clock_utc}" UTC"</div>
                    <div class="local">{clock_local}" local"</div>
                </div>
                <button
                    class="topbar-iconbtn"
                    title=theme_title
                    aria-label=theme_title
                    on:click=on_theme_click
                >
                    <span class="material-symbols-rounded">{theme_icon}</span>
                </button>
            </div>
        </header>
    }
}

#[component]
fn NavLink(href: &'static str, label: &'static str, icon: &'static str) -> impl IntoView {
    let loc = use_location();
    let href_owned = href.to_string();
    let is_active = move || {
        let path = loc.pathname.get();
        // Active if the route prefix matches — handles nested routes.
        if href_owned == "/cop" {
            path == "/" || path.starts_with(href_owned.as_str())
        } else {
            path.starts_with(href_owned.as_str())
        }
    };
    view! {
        <A
            href=href
            attr:class=move || if is_active() { "active" } else { "" }
        >
            <span class="material-symbols-rounded">{icon}</span>
            {label}
        </A>
    }
}

fn format_hms_utc(ms: f64) -> String {
    let d = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms));
    format!(
        "{:02}:{:02}:{:02}",
        d.get_utc_hours(),
        d.get_utc_minutes(),
        d.get_utc_seconds()
    )
}

fn format_hms_local(ms: f64) -> String {
    let d = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms));
    format!(
        "{:02}:{:02}:{:02}",
        d.get_hours(),
        d.get_minutes(),
        d.get_seconds()
    )
}

//! What a clip is called in the player and on its buttons.

use crate::state::{AppState, Detection};
use crate::ui::short_id;
use leptos::prelude::*;

const SHOWN_ID_CHARACTERS: usize = 12;

pub fn local_time_text(time_ns: i64) -> String {
    let milliseconds = (time_ns / 1_000_000) as f64;
    let date = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(milliseconds));
    date.to_locale_time_string("default").into()
}

/// "American Robin, 9:59:50 AM": the time tells two calls of one species apart.
pub fn call_clip_name(call: &Detection) -> String {
    let label = call.corrected_label().or(call.label.as_deref()).unwrap_or("Unnamed sound");
    match call.sound_time_ns.filter(|ns| *ns > 0) {
        Some(sound_time_ns) => format!("{label}, {}", local_time_text(sound_time_ns)),
        None => label.to_string(),
    }
}

/// The name of a call by its id, from the live list; `name_elsewhere` when it is not in it.
pub fn clip_name_of_call(state: &AppState, event_id: &str, name_elsewhere: Option<String>) -> Signal<String> {
    let detections = state.detections;
    let event_id = event_id.to_string();
    let last_resort = name_elsewhere.unwrap_or_else(|| format!("call {}", short_id(&event_id, SHOWN_ID_CHARACTERS)));
    Memo::new(move |previous: Option<&String>| {
        let live_name = detections.with(|calls| calls.iter().find(|call| call.event_id == event_id).map(call_clip_name));
        // A call that leaves the live list keeps its name.
        live_name.or_else(|| previous.cloned()).unwrap_or_else(|| last_resort.clone())
    })
    .into()
}

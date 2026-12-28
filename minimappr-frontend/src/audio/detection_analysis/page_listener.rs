//! Events of the whole page, before anything in it takes them.

use leptos::prelude::*;
use wasm_bindgen::prelude::Closure;
use wasm_bindgen::JsCast;

/// Until the owner goes. In the capture phase: "scroll" does not bubble, and a key can be kept
/// from what lies around the form.
pub(super) fn listen_before_the_page(event_name: &'static str, handle: impl Fn(web_sys::Event) + 'static) {
    let listener = StoredValue::new_local(Closure::<dyn Fn(web_sys::Event)>::new(handle));
    listener.with_value(|listener| {
        let callback = listener.as_ref().unchecked_ref();
        let _ = window().add_event_listener_with_callback_and_bool(event_name, callback, true);
    });
    on_cleanup(move || {
        listener.try_with_value(|listener| {
            let callback = listener.as_ref().unchecked_ref();
            let _ = window().remove_event_listener_with_callback_and_bool(event_name, callback, true);
        });
    });
}

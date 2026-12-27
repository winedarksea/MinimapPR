//! `request-guard.js`: every request of the page goes through it.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    /// `true` with each press of Stop: reads give up their connections and go on a few at a time.
    #[wasm_bindgen(js_namespace = ["globalThis", "requestGuard"], js_name = "setStopping")]
    pub fn hold_back_other_requests(is_stopping: bool);
}

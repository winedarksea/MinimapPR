//! The time zone the Analysis pages use unless their address names another.

use wasm_bindgen::JsCast;

/// IANA name from `Intl`; "UTC" when the browser has none.
pub fn browser_time_zone() -> String {
    let win = web_sys::window();
    let intl = win
        .as_ref()
        .and_then(|w| js_sys::Reflect::get(w, &"Intl".into()).ok());
    if let Some(intl) = intl {
        let dtf = js_sys::Reflect::get(&intl, &"DateTimeFormat".into()).ok();
        if let Some(dtf_ctor) = dtf {
            if let Ok(fn_v) = dtf_ctor.dyn_into::<js_sys::Function>() {
                if let Ok(instance) = js_sys::Reflect::construct(&fn_v, &js_sys::Array::new()) {
                    if let Ok(opts_fn_v) =
                        js_sys::Reflect::get(&instance, &"resolvedOptions".into())
                    {
                        if let Ok(opts_fn) = opts_fn_v.dyn_into::<js_sys::Function>() {
                            if let Ok(opts) = opts_fn.call0(&instance) {
                                if let Ok(v) = js_sys::Reflect::get(&opts, &"timeZone".into()) {
                                    if let Some(s) = v.as_string() {
                                        return s;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    "UTC".into()
}

//! "Now" for ages on screen. Rows are redrawn only when their record changes, so
//! without a clock of their own a displayed age would stand still.

use gloo_timers::callback::Interval;
use leptos::prelude::*;

const AGE_REFRESH_INTERVAL_MS: u32 = 1_000;

/// The browser clock in milliseconds, renewed until the calling component goes.
pub fn ticking_now_ms() -> ReadSignal<f64> {
    let (now_ms, set_now_ms) = signal(js_sys::Date::now());
    // Dropping the interval stops it; the owner drops the stored value.
    StoredValue::new_local(Interval::new(AGE_REFRESH_INTERVAL_MS, move || {
        set_now_ms.set(js_sys::Date::now());
    }));
    now_ms
}

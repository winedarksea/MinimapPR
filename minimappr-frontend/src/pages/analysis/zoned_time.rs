//! When a call was heard, on the clock of the zone the page shows.

use crate::event_text::UNKNOWN_TIME_TEXT;
use wasm_bindgen::prelude::*;

const NANOSECONDS_PER_MILLISECOND: f64 = 1_000_000.0;
const FORMAT_OPTIONS: [(&str, &str); 8] = [
    ("year", "numeric"), ("month", "2-digit"), ("day", "2-digit"), ("hour", "2-digit"), ("minute", "2-digit"),
    ("second", "2-digit"), ("hourCycle", "h23"), ("timeZoneName", "longOffset"),
];

/// "2026-11-01 01:30:05 −05:00". The offset tells the two hours apart when the clock goes back.
pub fn zoned_time_text(event_ns: Option<i64>, time_zone: &str) -> String {
    let Some(event_ns) = event_ns.filter(|ns| *ns > 0) else { return UNKNOWN_TIME_TEXT.to_string() };
    let milliseconds = event_ns as f64 / NANOSECONDS_PER_MILLISECOND;
    // The server knows the zone, or there would be no calls; the browser may not.
    text_in_zone(milliseconds, time_zone).or_else(|_| text_in_zone(milliseconds, "UTC")).unwrap_or_else(|_| UNKNOWN_TIME_TEXT.to_string())
}

fn text_in_zone(milliseconds: f64, time_zone: &str) -> Result<String, JsValue> {
    let options = js_sys::Object::new();
    for (name, value) in FORMAT_OPTIONS.into_iter().chain([("timeZone", time_zone)]) {
        js_sys::Reflect::set(&options, &name.into(), &value.into())?;
    }
    // Through `Reflect`, because js_sys' own constructor cannot report an unknown zone.
    let intl = js_sys::Reflect::get(&js_sys::global(), &"Intl".into())?;
    let constructor = js_sys::Reflect::get(&intl, &"DateTimeFormat".into())?.dyn_into::<js_sys::Function>()?;
    let format: js_sys::Intl::DateTimeFormat =
        js_sys::Reflect::construct(&constructor, &js_sys::Array::of2(&"en-US".into(), &options))?.unchecked_into();
    let parts = format.format_to_parts(&js_sys::Date::new(&milliseconds.into()));
    let part = |kind: &str| -> Result<String, JsValue> {
        parts
            .iter()
            .find(|part| js_sys::Reflect::get(part, &"type".into()).is_ok_and(|found| found == *kind))
            .and_then(|part| js_sys::Reflect::get(&part, &"value".into()).ok()?.as_string())
            .ok_or_else(|| JsValue::from_str(kind))
    };
    Ok(format!(
        "{}-{}-{} {}:{}:{} {}",
        part("year")?, part("month")?, part("day")?, part("hour")?, part("minute")?, part("second")?,
        offset_text(&part("timeZoneName")?)
    ))
}

/// "GMT-05:00" → "−05:00"; plain "GMT" is no offset at all.
fn offset_text(zone_name: &str) -> String {
    match zone_name.trim_start_matches("GMT") {
        "" => "+00:00".to_string(),
        offset => offset.replacen('-', "−", 1),
    }
}

#[cfg(test)]
mod tests {
    use super::offset_text;

    #[test]
    fn offsets_read_as_on_the_daily_page() {
        assert_eq!(["GMT-05:00", "GMT+05:30", "GMT"].map(offset_text), ["−05:00", "+05:30", "+00:00"]);
    }
}

//! How well a node's clock is disciplined, in words. Good timing is what TDOA needs.

use crate::event_text::duration_text;
use serde_json::Value;

const NANOSECONDS_PER_MICROSECOND: f64 = 1_000.0;
const NANOSECONDS_PER_MILLISECOND: f64 = 1_000_000.0;
const HOLDOVER_TIME_QUALITY: &str = "gps_holdover";

pub fn time_quality_label_and_color(time_quality: &str) -> (&'static str, &'static str) {
    match time_quality {
        "gps_locked" => ("GPS PPS Lock", "var(--mmp-sys-color-ok)"),
        HOLDOVER_TIME_QUALITY => ("GPS Holdover", "var(--mmp-sys-color-warn)"),
        "ntp_disciplined" | "ntp_sync" => ("NTP Sync", "var(--md-sys-color-tertiary)"),
        "free_running" => ("Server Receipt", "var(--mmp-sys-color-danger)"),
        _ => ("Unknown", "var(--md-sys-color-on-surface-variant)"),
    }
}

fn predicted_error_text(error_ns: f64) -> String {
    let error_ns = error_ns.abs();
    if error_ns < NANOSECONDS_PER_MICROSECOND {
        format!("±{error_ns:.0} ns")
    } else if error_ns < NANOSECONDS_PER_MILLISECOND {
        format!("±{:.1} µs", error_ns / NANOSECONDS_PER_MICROSECOND)
    } else {
        format!("±{:.1} ms", error_ns / NANOSECONDS_PER_MILLISECOND)
    }
}

/// "2 min · ±1.4 µs" while the node holds over. The reported time quality must agree:
/// after a new lock the diagnostics can be older than it.
pub fn holdover_text(time_quality: Option<&str>, diagnostics: Option<&Value>) -> Option<String> {
    if time_quality != Some(HOLDOVER_TIME_QUALITY) {
        return None;
    }
    let clock = diagnostics?.get("clock_holdover")?;
    if !clock.get("holdover_active").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    let age = clock
        .get("holdover_age_ms")
        .and_then(Value::as_f64)
        .map(|age_ms| duration_text(age_ms / 1_000.0))
        .unwrap_or_else(|| "duration not reported".to_string());
    Some(match clock.get("predicted_error_ns").and_then(Value::as_f64) {
        Some(error_ns) => format!("{age} · {}", predicted_error_text(error_ns)),
        None => age,
    })
}

/// The learned long-term crystal frequency, "-3.50 ppm ±0.25", once it is validated.
pub fn crystal_drift_text(diagnostics: Option<&Value>) -> Option<String> {
    let clock = diagnostics?.get("clock_holdover")?;
    if !clock.get("lt_valid").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    let drift_ppm = clock.get("lt_ppm").and_then(Value::as_f64)?;
    Some(match clock.get("lt_ppm_sigma").and_then(Value::as_f64) {
        Some(sigma) => format!("{drift_ppm:.2} ppm ±{sigma:.2}"),
        None => format!("{drift_ppm:.2} ppm"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holdover_is_told_only_while_the_node_reports_it() {
        let diagnostics = serde_json::json!({"clock_holdover": {
            "holdover_active": true, "holdover_age_ms": 125_000.0, "predicted_error_ns": -1_400.0,
            "lt_valid": true, "lt_ppm": -3.5, "lt_ppm_sigma": 0.25,
        }});
        assert_eq!(holdover_text(Some("gps_holdover"), Some(&diagnostics)).as_deref(), Some("2 min · ±1.4 µs"));
        assert_eq!(holdover_text(Some("gps_locked"), Some(&diagnostics)), None);
        assert_eq!(crystal_drift_text(Some(&diagnostics)).as_deref(), Some("-3.50 ppm ±0.25"));
        assert_eq!(crystal_drift_text(None), None);
    }
}

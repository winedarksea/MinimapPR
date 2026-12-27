//! The words for age, scores and places, so every view says the same thing.
//!
//! Callers pass the browser clock (`js_sys::Date::now()`), which keeps this
//! testable on the host. Coordinates come out only for a measured position.

// The packages that follow 0E use the rest of this module; remove when they have.
#![allow(dead_code)]

use crate::state::{Detection, GeoPoint, LocationEvidence};

pub const UNKNOWN_TIME_TEXT: &str = "time unknown";
pub const UNKNOWN_DISTANCE_TEXT: &str = "Distance unknown";
/// Classifying and reporting a call takes some seconds; above this it is news.
const REPORT_DELAY_NOTICE_SECONDS: f64 = 15.0;
/// Node and browser clocks may differ a little; that is not "the future".
const CLOCK_DIFFERENCE_TOLERANCE_SECONDS: f64 = 5.0;
const NANOSECONDS_PER_MILLISECOND: f64 = 1_000_000.0;
const NANOSECONDS_PER_SECOND: f64 = 1_000_000_000.0;
/// About one metre; the uncertainty is stated separately.
const COORDINATE_DECIMALS: i32 = 5;

/// Seconds since an event, negative when its clock is ahead. 0 is "not set".
fn elapsed_seconds(event_ns: Option<i64>, now_ms: f64) -> Option<f64> {
    event_ns
        .filter(|ns| *ns > 0)
        .map(|ns| (now_ms - ns as f64 / NANOSECONDS_PER_MILLISECOND) / 1_000.0)
}

/// "45 s", "3 min", "2 h 5 min", "3 d 4 h"; rounds down.
pub fn duration_text(seconds: f64) -> String {
    let seconds = seconds.max(0.0) as u64;
    let two_units = |large: u64, large_unit: &str, small: u64, small_unit: &str| match small {
        0 => format!("{large} {large_unit}"),
        _ => format!("{large} {large_unit} {small} {small_unit}"),
    };
    match seconds {
        0..=59 => format!("{seconds} s"),
        60..=3_599 => format!("{} min", seconds / 60),
        3_600..=86_399 => two_units(seconds / 3_600, "h", seconds % 3_600 / 60, "min"),
        _ => two_units(seconds / 86_400, "d", seconds % 86_400 / 3_600, "h"),
    }
}

/// "3 min ago". Give it the sound time, not the report time.
pub fn age_text(event_ns: Option<i64>, now_ms: f64) -> String {
    match elapsed_seconds(event_ns, now_ms) {
        None => UNKNOWN_TIME_TEXT.to_string(),
        Some(seconds) if seconds < -CLOCK_DIFFERENCE_TOLERANCE_SECONDS => {
            format!("{} ahead of this device's clock", duration_text(-seconds))
        }
        Some(seconds) if seconds < 1.0 => "just now".to_string(),
        Some(seconds) => format!("{} ago", duration_text(seconds)),
    }
}

/// CSS class next to an age. `lost_after_seconds` is the larger limit.
pub fn age_class(event_ns: Option<i64>, now_ms: f64, stale_after_seconds: f64, lost_after_seconds: f64) -> &'static str {
    match elapsed_seconds(event_ns, now_ms) {
        None => "age-unknown",
        Some(seconds) if seconds < stale_after_seconds => "age-fresh",
        Some(seconds) if seconds < lost_after_seconds => "age-stale",
        Some(_) => "age-lost",
    }
}

/// "Reported 2 min after it was heard", only for a report that came late.
pub fn report_delay_notice(sound_time_ns: Option<i64>, report_time_ns: Option<i64>) -> Option<String> {
    let sound_ns = sound_time_ns.filter(|ns| *ns > 0)?;
    let report_ns = report_time_ns.filter(|ns| *ns > 0)?;
    let delay_seconds = (report_ns - sound_ns) as f64 / NANOSECONDS_PER_SECOND;
    (delay_seconds >= REPORT_DELAY_NOTICE_SECONDS)
        .then(|| format!("Reported {} after it was heard", duration_text(delay_seconds)))
}

/// Percent of a 0..1 score. Only an exact 1 reads 100% and only an exact 0 reads 0%.
pub fn percent_text(score: f64) -> String {
    match (score * 100.0).round() {
        rounded if rounded >= 100.0 && score < 1.0 => ">99%".to_string(),
        rounded if rounded <= 0.0 && score > 0.0 => "<1%".to_string(),
        rounded => format!("{rounded:.0}%"),
    }
}

fn usable_score(score: Option<f64>) -> Option<f64> {
    score.filter(|score| (0.0..=1.0).contains(score))
}

/// Give it `label_confidence` only; `confidence` is about the location.
pub fn id_score_text(label_confidence: Option<f64>) -> String {
    match usable_score(label_confidence) {
        Some(score) => format!("ID score {}", percent_text(score)),
        None => "No ID score".to_string(),
    }
}

pub fn location_confidence_text(location_confidence: Option<f64>) -> String {
    match usable_score(location_confidence) {
        Some(score) => format!("Location confidence {}", percent_text(score)),
        None => "Location confidence not recorded".to_string(),
    }
}

/// "40.00016, -87.99972": signed, without N or E. For a position that is itself
/// measured, such as a node's; for a call use `located_coordinates_text`.
pub fn signed_coordinates_text(geo: &GeoPoint) -> Option<String> {
    if !(-90.0..=90.0).contains(&geo.lat) || !(-180.0..=180.0).contains(&geo.lon) {
        return None;
    }
    let scale = 10_f64.powi(COORDINATE_DECIMALS);
    // Adding 0.0 turns "-0" into "0".
    let rounded = |degrees: f64| (degrees * scale).round() / scale + 0.0;
    let decimals = COORDINATE_DECIMALS as usize;
    Some(format!("{:.decimals$}, {:.decimals$}", rounded(geo.lat), rounded(geo.lon)))
}

/// `None` unless the evidence says the position was measured.
pub fn located_coordinates_text(evidence: LocationEvidence, geo: Option<&GeoPoint>) -> Option<String> {
    match evidence {
        LocationEvidence::Located => geo.and_then(signed_coordinates_text),
        LocationEvidence::DirectionOnly | LocationEvidence::HeardOnly | LocationEvidence::Unknown => None,
    }
}

/// The word for each kind of evidence: legends, labels and lists use the same.
pub fn location_evidence_text(evidence: LocationEvidence) -> &'static str {
    match evidence {
        LocationEvidence::Located => "Estimated position",
        LocationEvidence::DirectionOnly => "Direction only",
        LocationEvidence::HeardOnly => "Heard nearby",
        LocationEvidence::Unknown => "Location not recorded",
    }
}

/// "060° ± 12° from orchard", compass degrees.
pub fn bearing_text(bearing_deg: f64, half_width_deg: f64, origin_node_id: &str) -> String {
    let compass_degrees = bearing_deg.rem_euclid(360.0).round() % 360.0;
    format!("{compass_degrees:03.0}° ± {half_width_deg:.0}° from {origin_node_id}")
}

/// Where a detection was, in one line, claiming no more than its evidence.
pub fn detection_location_text(detection: &Detection) -> String {
    let evidence = detection.location_evidence();
    let evidence_text = location_evidence_text(evidence);
    match evidence {
        LocationEvidence::Located => located_coordinates_text(evidence, detection.position_geo.as_ref())
            .unwrap_or_else(|| "Position not recorded".to_string()),
        LocationEvidence::DirectionOnly => match &detection.solve_bearing {
            Some(bearing) => format!(
                "{} · {UNKNOWN_DISTANCE_TEXT}",
                bearing_text(bearing.bearing_deg, bearing.half_width_deg, &bearing.origin_node_id)
            ),
            None => format!("{evidence_text} · {UNKNOWN_DISTANCE_TEXT}"),
        },
        LocationEvidence::HeardOnly => match detection.node_id.as_deref() {
            Some(node_id) => format!("{evidence_text} · {node_id}"),
            None => evidence_text.to_string(),
        },
        LocationEvidence::Unknown => evidence_text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW_MS: f64 = 1_781_103_600_000.0;

    fn seconds_ago(seconds: i64) -> Option<i64> {
        Some(1_781_103_600_000_000_000 - seconds * 1_000_000_000)
    }

    fn detection(value: serde_json::Value) -> Detection {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn a_late_report_shows_the_age_of_the_sound_and_a_notice() {
        assert_eq!(age_text(seconds_ago(180), NOW_MS), "3 min ago");
        assert_eq!(age_text(seconds_ago(2), NOW_MS), "2 s ago");
        assert_eq!(
            report_delay_notice(seconds_ago(180), seconds_ago(2)).as_deref(),
            Some("Reported 2 min after it was heard")
        );
        assert_eq!(report_delay_notice(seconds_ago(20), seconds_ago(17)), None);
        assert_eq!(report_delay_notice(None, seconds_ago(2)), None);
    }

    #[test]
    fn unknown_and_future_times_are_words() {
        assert_eq!(age_text(None, NOW_MS), UNKNOWN_TIME_TEXT);
        assert_eq!(age_text(Some(0), NOW_MS), UNKNOWN_TIME_TEXT);
        assert_eq!(age_text(seconds_ago(-2), NOW_MS), "just now");
        assert_eq!(age_text(seconds_ago(-120), NOW_MS), "2 min ahead of this device's clock");
        assert_eq!(age_class(None, NOW_MS, 30.0, 300.0), "age-unknown");
        assert_eq!(age_class(seconds_ago(31), NOW_MS, 30.0, 300.0), "age-stale");
    }

    #[test]
    fn durations_use_at_most_two_units() {
        assert_eq!(duration_text(59.9), "59 s");
        assert_eq!(duration_text(7_500.0), "2 h 5 min");
        assert_eq!(duration_text(7_200.0), "2 h");
        assert_eq!(duration_text(100_000.0), "1 d 3 h");
    }

    #[test]
    fn the_id_score_is_never_the_location_confidence() {
        let robin = detection(serde_json::json!({"id": "a", "confidence": 0.12, "label_confidence": 0.95}));
        assert_eq!(id_score_text(robin.label_confidence), "ID score 95%");
        assert_eq!(location_confidence_text(robin.confidence), "Location confidence 12%");
        assert_eq!(id_score_text(None), "No ID score");
        assert_eq!(id_score_text(Some(f64::NAN)), "No ID score");
        assert_eq!(id_score_text(Some(0.999)), "ID score >99%");
        assert_eq!(id_score_text(Some(0.001)), "ID score <1%");
    }

    #[test]
    fn coordinates_are_signed_and_only_for_a_measured_position() {
        let geo = serde_json::json!({"lat": 40.0001619, "lon": -87.9997182, "alt_m": 226.0});
        let text = |mode: &str| {
            detection_location_text(&detection(serde_json::json!({
                "id": "a", "source_node_id": "orchard", "spatial_display_mode": mode, "position_geo": geo,
            })))
        };
        assert_eq!(text("localized"), "40.00016, -87.99972");
        assert_eq!(text("bearing_only"), "Direction only · Distance unknown");
        assert_eq!(text("node_only"), "Heard nearby · orchard");
        assert_eq!(text("something_new"), "Location not recorded");
    }

    #[test]
    fn a_bearing_names_its_origin_and_the_unknown_distance() {
        let jay = detection(serde_json::json!({
            "id": "call-3", "spatial_display_mode": "bearing_only",
            "feature_summary": {"localization_solve_bearing": {
                "origin_node_id": "orchard", "bearing_deg": 60.0, "half_width_deg": 12.0,
                "elevation_deg": 8.0, "range_observable": false,
            }},
        }));
        assert_eq!(detection_location_text(&jay), "060° ± 12° from orchard · Distance unknown");
        assert_eq!(bearing_text(359.8, 5.0, "creek"), "000° ± 5° from creek");
    }

    #[test]
    fn impossible_coordinates_give_no_text() {
        let point = |lat: f64, lon: f64| GeoPoint { lat, lon, alt_m: None };
        assert_eq!(signed_coordinates_text(&point(f64::NAN, 0.0)), None);
        assert_eq!(signed_coordinates_text(&point(91.0, 0.0)), None);
        assert_eq!(signed_coordinates_text(&point(-0.000001, 0.0)).as_deref(), Some("0.00000, 0.00000"));
    }

    /// The answer recorded from the real server for the browser harness.
    #[test]
    fn the_recorded_scene_reads_as_it_happened() {
        let calls: Vec<Detection> =
            serde_json::from_str(include_str!("../tests/ux/fixtures/detections.json")).unwrap();
        let call = |id: &str| calls.iter().find(|call| call.event_id == id).unwrap();
        let late = call("call-5");
        assert_eq!(age_text(late.sound_time_ns, NOW_MS), "3 min ago");
        assert_eq!(age_text(late.report_time_ns, NOW_MS), "2 s ago");
        assert_eq!(detection_location_text(call("call-0")), "40.00016, -87.99972");
        assert_eq!(detection_location_text(call("call-1")), "Heard nearby · orchard");
        assert_eq!(detection_location_text(call("call-3")), "060° ± 12° from orchard · Distance unknown");
        assert!(calls.iter().all(|call| call.review_state == crate::state::ReviewState::Unreviewed));
    }
}

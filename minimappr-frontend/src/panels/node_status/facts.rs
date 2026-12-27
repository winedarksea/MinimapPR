//! What a node card says about its node: the line under the name and the details.

use super::timing_text::{crystal_drift_text, holdover_text, time_quality_label_and_color};
use crate::event_text::{age_text, duration_text, signed_coordinates_text};
use crate::state::{NodeStatus, GeoPoint};
use leptos::prelude::*;

const NOT_REPORTED: &str = "-";

fn or_not_reported(text: Option<String>) -> String {
    text.filter(|text| !text.is_empty()).unwrap_or_else(|| NOT_REPORTED.to_string())
}

/// A node's own position; its height only when it is known.
pub fn node_position_text(geo: &GeoPoint) -> Option<String> {
    let coordinates = signed_coordinates_text(geo)?;
    Some(match geo.alt_m {
        Some(altitude_m) => format!("{coordinates} · altitude {altitude_m:.0} m"),
        None => coordinates,
    })
}

pub fn local_position_text(position_m: Option<&Vec<f64>>) -> Option<String> {
    match position_m?.as_slice() {
        [east, north, up, ..] => Some(format!("[{east:.2}, {north:.2}, {up:.2}] m")),
        _ => None,
    }
}

/// Only `no_audio` means that the node delivers none. When the audio buffer belongs to
/// another process (`external_ingest_process`), this server cannot tell how fresh it is.
pub fn audio_status_label(node: &NodeStatus) -> Option<&'static str> {
    let status = node.audio_debug.as_ref()?.status.as_deref()?;
    Some(match status {
        "recent" => "Audio arriving",
        "stale" => "No new audio",
        "no_audio" => "No audio received",
        "external_ingest_process" => "Audio goes to another process",
        _ => "Audio unknown",
    })
}

pub fn channel_count(node: &NodeStatus) -> u32 {
    node.audio_debug.as_ref().and_then(|audio| audio.sensor_count).or(node.channel_count).unwrap_or(0)
}

/// Short facts under the node's name, those that are known.
pub fn node_card_facts(node: &NodeStatus, now_ms: f64) -> Vec<String> {
    let gps_signal = node.metadata.as_ref().and_then(|metadata| metadata.gps.as_ref()).and_then(|gps| gps.signal.as_ref());
    let gps = match (gps_signal, node.gps_fix) {
        (Some(signal), _) => Some(format!("GPS {signal}")),
        (None, Some(true)) => Some("GPS fix".to_string()),
        (None, Some(false)) => Some("GPS no-fix".to_string()),
        (None, None) => None,
    };
    let environment = node.latest_environment.as_ref();
    let temperature_c = environment.and_then(|environment| environment.temperature_c).or(node.temperature_c);
    let humidity = environment.and_then(|environment| environment.humidity_fraction).or(node.humidity);
    let channels = channel_count(node);
    let active_channels = node.audio_debug.as_ref().and_then(|audio| audio.active_sensor_count).unwrap_or(0);
    let last_seen = match (node.last_seen_seconds_ago, node.last_contact_ns()) {
        (Some(seconds), _) => Some(format!("seen {} ago", duration_text(seconds))),
        (None, Some(_)) => Some(format!("seen {}", age_text(node.last_contact_ns(), now_ms))),
        (None, None) => None,
    };
    [
        gps,
        temperature_c.map(|celsius| format!("{celsius:.1}°C")),
        humidity.map(|fraction| format!("{:.0}% RH", fraction * 100.0)),
        (channels > 0).then(|| format!("ch {active_channels}/{channels}")),
        last_seen,
        environment
            .and_then(|environment| environment.timestamp_ns)
            .map(|measured_ns| format!("env {}", age_text(Some(measured_ns), now_ms))),
        node.firmware_version.clone().filter(|version| !version.is_empty()),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn environment_details(node: &NodeStatus) -> [(&'static str, String); 4] {
    let environment = node.latest_environment.as_ref();
    let measured = |value: Option<f64>, text: fn(f64) -> String| or_not_reported(value.map(text));
    let wind_speed = measured(environment.and_then(|environment| environment.wind_speed_mps), |speed| format!("{speed:.1} m/s"));
    let wind_direction =
        measured(environment.and_then(|environment| environment.wind_dir_deg), |degrees| format!("{degrees:.0}°"));
    let source = environment
        .and_then(|environment| environment.metadata.as_ref()?.get("source")?.as_str().map(str::to_string));
    [
        ("Env pressure", measured(environment.and_then(|environment| environment.pressure_pa), |pascal| format!("{pascal:.0} Pa"))),
        ("Env wind", format!("{wind_speed} @ {wind_direction}")),
        ("Env solar", measured(environment.and_then(|environment| environment.solar_lux), |lux| format!("{lux:.0} lux"))),
        ("Env source", or_not_reported(source)),
    ]
}

fn audio_details(node: &NodeStatus) -> [(&'static str, String); 4] {
    let audio = node.audio_debug.as_ref();
    [
        ("Audio status", audio.and_then(|audio| audio.status.clone()).unwrap_or_else(|| "unknown".to_string())),
        ("Audio sample rate", or_not_reported(audio.and_then(|audio| audio.sample_rate_hz).map(|rate| format!("{rate:.0} Hz")))),
        ("Audio age", or_not_reported(audio.and_then(|audio| audio.age_seconds).map(duration_text))),
        ("Audio RMS", or_not_reported(audio.and_then(|audio| audio.rms).map(|rms| format!("{rms:.5}")))),
    ]
}

/// Label and value of everything the card's details list, clock quality apart.
fn node_details(node: &NodeStatus) -> Vec<(&'static str, String)> {
    let gps_source =
        node.metadata.as_ref().and_then(|metadata| metadata.gps.as_ref()).and_then(|gps| gps.position_source.clone());
    let failed_self_tests = node.bit_failure_codes.as_ref().filter(|codes| !codes.is_empty()).map(|codes| codes.join(", "));
    let mut details = vec![
        ("Position", or_not_reported(node.position_geo.as_ref().and_then(node_position_text))),
        ("Local", or_not_reported(local_position_text(node.position_m.as_ref()))),
        ("GPS source", or_not_reported(gps_source)),
        ("Type", or_not_reported(node.node_type.clone())),
        ("Mobility", or_not_reported(node.mobility.clone())),
        ("Capabilities", or_not_reported(node.capabilities.as_ref().map(|capabilities| capabilities.join(", ")))),
        ("Failed self-tests", failed_self_tests.unwrap_or_else(|| "none reported".to_string())),
    ];
    details.extend(crystal_drift_text(node.latest_timing_diagnostics.as_ref()).map(|drift| ("Clock drift", drift)));
    details.extend(environment_details(node));
    details.extend(audio_details(node));
    details
}

pub fn node_details_view(node: &NodeStatus) -> impl IntoView + use<> {
    let time_quality = node.latest_time_quality.as_deref();
    let clock = time_quality.map(time_quality_label_and_color);
    let holdover = holdover_text(time_quality, node.latest_timing_diagnostics.as_ref());
    view! {
        <div class="node-detail-label">"Time precision"</div>
        <div>
            {match clock {
                Some((label, color)) => view! {
                    <span style=format!("color: {color}; font-weight: 600")>{label}</span>
                }.into_any(),
                None => NOT_REPORTED.into_any(),
            }}
            {holdover.map(|detail| view! { <span class="node-holdover-detail">{format!(" · {detail}")}</span> })}
        </div>
        {node_details(node).into_iter().map(|(label, value)| view! {
            <div class="node-detail-label">{label}</div>
            <div>{value}</div>
        }).collect_view()}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_altitude_is_not_zero() {
        let geo = |alt_m| GeoPoint { lat: 40.0, lon: -88.0, alt_m };
        assert_eq!(node_position_text(&geo(None)).as_deref(), Some("40.00000, -88.00000"));
        assert_eq!(node_position_text(&geo(Some(225.4))).as_deref(), Some("40.00000, -88.00000 · altitude 225 m"));
    }

    #[test]
    fn a_card_lists_only_what_the_node_reported() {
        let node: NodeStatus = serde_json::from_value(serde_json::json!({"id": "ridge", "gps_fix": false})).unwrap();
        assert_eq!(node_card_facts(&node, 0.0), ["GPS no-fix"]);
        assert_eq!(audio_status_label(&node), None);
    }
}

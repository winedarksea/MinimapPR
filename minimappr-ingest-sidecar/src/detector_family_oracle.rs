//! Hidden `detector-family-oracle` subcommand: runs the Rust detector-family
//! code on JSON cases from stdin and prints one result per case, so Python
//! tests can compare against the live Rust implementation.
//!
//! Case kinds:
//! - `resolve_policies` (0A): `{policies, family_enables}` ->
//!   `{policies: {family: resolved policy}}` or `{error}`.
//! - `sustained_narrowband_default_configuration` (2B): `{}` ->
//!   `{configuration}` (the Rust defaults, so Python's defaults cannot drift).
//! - `sustained_narrowband_detector` (2B): `{sample_rate_hz, configuration?
//!   (partial override), blocks: [{first_sample_index, channels: [[f32]]}],
//!   record_frame_diagnostics?}` -> `{events, frame_diagnostics, band_layouts,
//!   hop_length_samples, analysis_window_samples, stream_discontinuities}` or
//!   `{error}` (an unusable sample rate or configuration).

use std::io::Read;

use minimappr_core::detector_families::sustained_narrowband_detector::{
    SustainedNarrowbandDetector, SustainedNarrowbandDetectorConfiguration,
};
use minimappr_core::detector_families::{
    detector_family_policy_overrides_from_value, resolve_detector_family_policies,
    DetectorFamilyEnables,
};
use serde_json::{json, Value};

type OracleResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub(crate) fn run_detector_family_oracle() -> OracleResult<()> {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let request: Value = serde_json::from_str(&input)?;
    let cases = request["cases"]
        .as_array()
        .ok_or("expected {\"cases\": [...]}")?;
    let results = cases
        .iter()
        .map(run_case)
        .collect::<OracleResult<Vec<_>>>()?;
    println!("{}", json!({ "results": results }));
    Ok(())
}

fn run_case(case: &Value) -> OracleResult<Value> {
    match case["kind"].as_str() {
        Some("resolve_policies") => run_resolve_policies_case(case),
        Some("sustained_narrowband_default_configuration") => Ok(json!({
            "configuration": SustainedNarrowbandDetectorConfiguration::default()
        })),
        Some("sustained_narrowband_detector") => run_sustained_narrowband_detector_case(case),
        other => Err(format!("unknown detector-family oracle case kind {other:?}").into()),
    }
}

/// A policy error is a result (the parity test compares messages), not a failure.
fn run_resolve_policies_case(case: &Value) -> OracleResult<Value> {
    let enables: DetectorFamilyEnables = serde_json::from_value(case["family_enables"].clone())?;
    let resolved = detector_family_policy_overrides_from_value(&case["policies"])
        .and_then(|overrides| resolve_detector_family_policies(&overrides, enables));
    Ok(match resolved {
        Ok(policy_set) => json!({ "policies": policy_set.policies }),
        Err(error) => json!({ "error": error }),
    })
}

#[derive(serde::Deserialize)]
struct OracleAudioBlock {
    first_sample_index: u64,
    channels: Vec<Vec<f32>>,
}

/// A configuration or sample-rate error is a result (the parity test checks
/// both languages reject it), not an oracle failure.
fn run_sustained_narrowband_detector_case(case: &Value) -> OracleResult<Value> {
    let sample_rate_hz = case["sample_rate_hz"]
        .as_u64()
        .and_then(|rate| u32::try_from(rate).ok())
        .ok_or("sustained_narrowband_detector needs an integer sample_rate_hz")?;
    let configuration: SustainedNarrowbandDetectorConfiguration = match case.get("configuration") {
        Some(value) if !value.is_null() => match serde_json::from_value(value.clone()) {
            Ok(configuration) => configuration,
            Err(error) => return Ok(json!({ "error": error.to_string() })),
        },
        _ => SustainedNarrowbandDetectorConfiguration::default(),
    };
    let blocks: Vec<OracleAudioBlock> = serde_json::from_value(case["blocks"].clone())?;
    let mut detector = match SustainedNarrowbandDetector::new(configuration, sample_rate_hz) {
        Ok(detector) => detector,
        Err(error) => return Ok(json!({ "error": error })),
    };
    if case["record_frame_diagnostics"].as_bool().unwrap_or(false) {
        detector.record_frame_diagnostics();
    }
    let mut events = Vec::new();
    for block in &blocks {
        events.extend(detector.process_block(block.first_sample_index, &block.channels));
    }
    let band_layouts: Vec<Value> = detector
        .band_layouts()
        .iter()
        .map(|layout| {
            json!({
                "low_edge_hz": layout.low_edge_hz,
                "high_edge_hz": layout.high_edge_hz,
                "first_bin": layout.first_bin,
                "end_bin": layout.end_bin,
            })
        })
        .collect();
    let stage1 = detector.stage1_configuration();
    Ok(json!({
        "events": events,
        "frame_diagnostics": detector.frame_diagnostics(),
        "band_layouts": band_layouts,
        "hop_length_samples": stage1.hop_length_samples,
        "analysis_window_samples": stage1.analysis_window_samples,
        "stream_discontinuities": detector.stream_discontinuities(),
    }))
}

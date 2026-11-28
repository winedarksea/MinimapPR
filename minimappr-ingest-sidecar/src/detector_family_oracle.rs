//! Hidden `detector-family-oracle` subcommand: runs the Rust detector-family
//! code on JSON cases from stdin and prints one result per case, so Python
//! tests can compare against the live Rust implementation.
//!
//! Case kinds:
//! - `resolve_policies` (0A): `{policies, family_enables}` ->
//!   `{policies: {family: resolved policy}}` or `{error}`.
//! - Plan package 2B adds the sustained narrowband detector's case kind here
//!   (frames in, open/close decisions out).

use std::io::Read;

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

//! Hidden `sensor-polarity-oracle` subcommand: runs the sidecar's SRP solve
//! (`srp_phat::estimate_tetrahedral_steering_with_solve_constraints`, the
//! positive-lobe intra-array GCC-PHAT included) and its
//! [`SensorPolarityMonitor`] over a sequence of solves read as JSON from
//! stdin. Driven by `tests/test_sensor_polarity.py`, which runs the same
//! windows through the Python solver and `SensorPolarityMonitor`.
//!
//! Input: `{config: {decisive_lobe_ratio, min_decisive_pairs, inverted_fraction},
//! sample_rate_hz, sound_speed_mps, interp_factor?, band_policy?: {...},
//! sensor_ids, mic_positions_m, solves: [[[samples per channel]]]}`.
//! Output: `{pair_checks: [[{sensor_a, sensor_b, negative_to_positive_peak_ratio}]],
//! snapshot}`; a non-finite ratio prints as the string `"inf"` (nothing
//! positive) or `"nan"` (an all-zero window), which Python `float()` reads.

use std::io::Read;

use minimappr_core::localization_band_policy::LocalizationBandPolicy;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::dsp_sensor_polarity_monitor::{
    pair_polarity_checks, SensorPolarityCheckConfig, SensorPolarityMonitor,
};
use minimappr_core::srp_phat;

type OracleResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Deserialize)]
struct OracleConfig {
    decisive_lobe_ratio: f64,
    min_decisive_pairs: u64,
    inverted_fraction: f64,
}

#[derive(Deserialize, Default)]
struct OracleBandPolicy {
    band_min_hz: Option<f32>,
    intra_array_band_max_hz: Option<f32>,
    cross_node_band_max_hz: Option<f32>,
    cross_node_window_taper_fraction: Option<f32>,
    intra_array_window_taper_fraction: Option<f32>,
    intra_array_phat_beta: Option<f32>,
    cross_node_phat_beta: Option<f32>,
}

impl OracleBandPolicy {
    fn resolve(&self) -> LocalizationBandPolicy {
        let mut policy = LocalizationBandPolicy::default();
        let set = |field: &mut f32, value: Option<f32>| {
            if let Some(value) = value {
                *field = value;
            }
        };
        set(&mut policy.band_min_hz, self.band_min_hz);
        set(&mut policy.intra_array_band_max_hz, self.intra_array_band_max_hz);
        set(&mut policy.cross_node_band_max_hz, self.cross_node_band_max_hz);
        set(
            &mut policy.cross_node_window_taper_fraction,
            self.cross_node_window_taper_fraction,
        );
        set(
            &mut policy.intra_array_window_taper_fraction,
            self.intra_array_window_taper_fraction,
        );
        set(&mut policy.intra_array_phat_beta, self.intra_array_phat_beta);
        set(&mut policy.cross_node_phat_beta, self.cross_node_phat_beta);
        policy
    }
}

#[derive(Deserialize)]
struct OracleRequest {
    config: OracleConfig,
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    interp_factor: Option<usize>,
    #[serde(default)]
    band_policy: OracleBandPolicy,
    sensor_ids: Vec<String>,
    mic_positions_m: Vec<[f32; 3]>,
    solves: Vec<Vec<Vec<f32>>>,
}

pub(crate) fn run_sensor_polarity_oracle() -> OracleResult<()> {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let request: OracleRequest = serde_json::from_str(&input)?;
    let config = SensorPolarityCheckConfig {
        decisive_lobe_ratio: request.config.decisive_lobe_ratio,
        min_decisive_pairs: request.config.min_decisive_pairs,
        inverted_fraction: request.config.inverted_fraction,
    }
    .validated()?;
    let mut monitor = SensorPolarityMonitor::new(config);
    let defaults = srp_phat::SrpPhatConfig::default();
    let solve_config = srp_phat::SrpPhatConfig {
        band_policy: request.band_policy.resolve(),
        interp_factor: request.interp_factor.unwrap_or(defaults.interp_factor),
        ..defaults
    };
    let sensor_ids: Vec<&str> = request.sensor_ids.iter().map(String::as_str).collect();
    let mut pair_checks_by_solve = Vec::with_capacity(request.solves.len());
    for windows in &request.solves {
        let active_channels: Vec<usize> = (0..windows.len()).collect();
        let evaluation = srp_phat::estimate_tetrahedral_steering(
            windows,
            &active_channels,
            &request.mic_positions_m,
            request.sample_rate_hz,
            request.sound_speed_mps,
            solve_config,
        );
        let checks = pair_polarity_checks(&evaluation.pair_tdoas, &sensor_ids);
        monitor.record(&checks);
        let checks_json: Vec<Value> = checks
            .iter()
            .map(|check| {
                let ratio = check.negative_to_positive_peak_ratio;
                json!({
                    "sensor_a": check.sensor_a,
                    "sensor_b": check.sensor_b,
                    "negative_to_positive_peak_ratio": if ratio.is_finite() {
                        json!(ratio)
                    } else {
                        json!(ratio.to_string().to_lowercase())
                    },
                })
            })
            .collect();
        pair_checks_by_solve.push(checks_json);
    }
    println!(
        "{}",
        json!({ "pair_checks": pair_checks_by_solve, "snapshot": monitor.snapshot() })
    );
    Ok(())
}

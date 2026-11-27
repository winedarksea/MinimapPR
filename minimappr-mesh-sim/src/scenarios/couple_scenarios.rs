//! Field app skeleton A: a 2-phone couple (bench geometry, 1.5 m apart)
//! hears calls at broadside, 45° either way, end-fire at each end and in the
//! near field. No fix is possible; every call should come back as a logged
//! `CoupleBearing` whose cone matches the truth.
//!
//! Metrics, per call (each scripted call has its own species label, which
//! the bearing record carries, so records are matched to truth by label):
//! - cone error: logged θ vs the exact TDOA's far-field-equivalent angle
//!   (measurement error: picks, clocks, baseline);
//! - ray error: θ vs the horizontal direction from the couple's midpoint to
//!   the bird, on the correct mirror ray (what the plot draws; adds the
//!   near-field and elevation bias of drawing a cone as a flat ray);
//! - nearer end: `nearer_node` is the phone the bird is closer to (None
//!   counts only when the bird is within the TDOA σ of broadside).

use minimappr_core::protocol::detection_messages::CoupleBearingRecord;
use minimappr_core::protocol::wire_codes::BirdEntityState;
use minimappr_core::protocol::FieldMessage;

use crate::audio_world::AcousticMode;
use crate::device_spec::DeviceSpec;
use crate::invariants::ensure;
use crate::scenario::{ScenarioSpec, DEFAULT_CALL_LEVEL_DB_SPL};
use crate::scenario_outcome::ScenarioOutcome;

use super::{report, run_checked, ScenarioReport};

const PHONE_HEIGHT_M: f64 = 1.4;
const COUPLE_BASELINE_M: f64 = 1.5;
const CONFIDENT_SCORE: f32 = 0.85;
/// First species label of the scripted calls (one label per call).
const FIRST_CALL_LABEL: u32 = 900;
const FIRST_CALL_S: f64 = 22.0;
const CALL_SPACING_S: f64 = 7.0;
const FAR_RANGE_M: f64 = 12.0;
const NEAR_RANGE_M: f64 = 2.0;
const BIRD_HEIGHT_M: f64 = 4.0;
/// Per-seed gates: most calls bearing'd, every cone within 3σ (no floor:
/// σ must carry the error itself), nearer end right on every call off
/// broadside.
const MINIMUM_BEARING_FRACTION: f64 = 0.8;
const CONE_ERROR_SIGMA_GATE: f64 = 3.0;
/// Cross-seed σ honesty: at least this fraction of bearings within 2σ (a
/// Gaussian gives 95%; the slack allows non-Gaussian slips).
pub const SIGMA_HONESTY_MULTIPLE: f64 = 2.0;
pub const MINIMUM_WITHIN_SIGMA_HONESTY_FRACTION: f64 = 0.85;

/// (label, angle from the A → B axis, range from the midpoint) of each call.
fn couple_calls() -> Vec<(u32, f64, f64)> {
    let quarter = std::f64::consts::FRAC_PI_4;
    [(2.0, FAR_RANGE_M), (1.0, FAR_RANGE_M), (3.0, FAR_RANGE_M), (0.0, FAR_RANGE_M), (4.0, FAR_RANGE_M), (1.0, NEAR_RANGE_M), (3.0, NEAR_RANGE_M)]
        .iter()
        .enumerate()
        .map(|(index, (quarters, range_m))| (FIRST_CALL_LABEL + index as u32, quarters * quarter, *range_m))
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoupleBearingMetrics {
    pub calls: usize,
    pub bearings: usize,
    pub cone_errors_rad: Vec<f64>,
    pub cone_sigmas_rad: Vec<f64>,
    pub ray_errors_rad: Vec<f64>,
    pub nearer_end_correct: usize,
    pub nearer_end_judged: usize,
    pub lines: Vec<String>,
}

impl CoupleBearingMetrics {
    pub fn summary(&self) -> String {
        let max = |values: &[f64]| values.iter().copied().fold(0.0, f64::max).to_degrees();
        let median = |values: &[f64]| {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN).to_degrees()
        };
        format!(
            "{}/{} calls bearing'd; cone error median {:.2}° max {:.2}°; ray error median {:.2}° max {:.2}°; nearer end {}/{} right",
            self.bearings,
            self.calls,
            median(&self.cone_errors_rad),
            max(&self.cone_errors_rad),
            median(&self.ray_errors_rad),
            max(&self.ray_errors_rad),
            self.nearer_end_correct,
            self.nearer_end_judged
        )
    }
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

pub fn couple_bearing_metrics(outcome: &ScenarioOutcome) -> CoupleBearingMetrics {
    let records: Vec<CoupleBearingRecord> = outcome
        .host_log_records()
        .into_iter()
        .filter_map(|message| if let FieldMessage::CoupleBearing(record) = message { Some(record) } else { None })
        .collect();
    let sound_speed = outcome.world.sound_speed_mps;
    let mut metrics = CoupleBearingMetrics {
        calls: outcome.spec.calls.len(),
        bearings: 0,
        cone_errors_rad: Vec::new(),
        cone_sigmas_rad: Vec::new(),
        ray_errors_rad: Vec::new(),
        nearer_end_correct: 0,
        nearer_end_judged: 0,
        lines: Vec::new(),
    };
    for call in &outcome.spec.calls {
        let Some(record) = records.iter().find(|record| record.species_belief.first().is_some_and(|top| top.label_id == call.species_label)) else {
            metrics.lines.push(format!("label {}: no bearing", call.species_label));
            continue;
        };
        metrics.bearings += 1;
        let a = outcome.world.position(record.node_a.0 as usize, call.time_s);
        let b = outcome.world.position(record.node_b.0 as usize, call.time_s);
        let source = call.position_m;
        let true_baseline = distance(a, b);
        let true_tdoa_s = (distance(source, a) - distance(source, b)) / sound_speed;
        let true_cone = (sound_speed * true_tdoa_s / true_baseline).clamp(-1.0, 1.0).acos();
        let axis = [(b[0] - a[0]) / true_baseline, (b[1] - a[1]) / true_baseline];
        let midpoint = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        let to_source = [source[0] - midpoint[0], source[1] - midpoint[1]];
        let horizontal_angle = ((axis[0] * to_source[0] + axis[1] * to_source[1]) / to_source[0].hypot(to_source[1])).clamp(-1.0, 1.0).acos();
        let cone_error = (record.cone_angle_rad - true_cone).abs();
        let ray_error = (record.cone_angle_rad - horizontal_angle).abs();
        metrics.cone_errors_rad.push(cone_error);
        metrics.cone_sigmas_rad.push(record.cone_sigma_rad);
        metrics.ray_errors_rad.push(ray_error);
        let truly_nearer = if distance(source, b) < distance(source, a) { record.node_b } else { record.node_a };
        let near_broadside = true_tdoa_s.abs() <= record.tdoa_sigma_s;
        if !near_broadside {
            metrics.nearer_end_judged += 1;
            if record.nearer_node == Some(truly_nearer) {
                metrics.nearer_end_correct += 1;
            }
        }
        metrics.lines.push(format!(
            "label {}: θ {:.2}° (σ {:.2}°) truth {:.2}° ray-truth {:.2}°; τ {:.1} µs truth {:.1} µs; d {:.3} m; nearer {:?}",
            call.species_label,
            record.cone_angle_rad.to_degrees(),
            record.cone_sigma_rad.to_degrees(),
            true_cone.to_degrees(),
            horizontal_angle.to_degrees(),
            record.tdoa_s * 1e6,
            true_tdoa_s * 1e6,
            record.baseline_m,
            record.nearer_node
        ));
    }
    metrics
}

/// Two phones 1.5 m apart (the bench pose) and seven calls around them.
pub fn couple_bearing_spec() -> ScenarioSpec {
    let devices = vec![
        DeviceSpec::android_at([0.0, 0.0, PHONE_HEIGHT_M]),
        DeviceSpec::android_at([COUPLE_BASELINE_M, 0.0, PHONE_HEIGHT_M]),
    ];
    let midpoint = [COUPLE_BASELINE_M / 2.0, 0.0];
    let calls = couple_calls();
    let duration_s = FIRST_CALL_S + CALL_SPACING_S * calls.len() as f64 + CALL_SPACING_S;
    let mut spec = ScenarioSpec::new("couple_bearing", duration_s, devices);
    for (index, (label, angle, range_m)) in calls.into_iter().enumerate() {
        let position = [midpoint[0] + range_m * angle.cos(), midpoint[1] + range_m * angle.sin(), BIRD_HEIGHT_M];
        spec = spec.call_bird(FIRST_CALL_S + CALL_SPACING_S * index as f64, position, label, CONFIDENT_SCORE, DEFAULT_CALL_LEVEL_DB_SPL);
    }
    spec
}

pub fn couple_bearing(seed: u64) -> Result<ScenarioReport, String> {
    report("couple_bearing", seed, (|| {
        let outcome = run_checked(couple_bearing_spec(), seed)?;
        let metrics = couple_bearing_metrics(&outcome);
        let detail = || format!("{}\n  {}", metrics.summary(), metrics.lines.join("\n  "));
        ensure(metrics.bearings as f64 >= MINIMUM_BEARING_FRACTION * metrics.calls as f64, detail)?;
        ensure(metrics.nearer_end_correct == metrics.nearer_end_judged, detail)?;
        let within_gate = metrics
            .cone_errors_rad
            .iter()
            .zip(&metrics.cone_sigmas_rad)
            .all(|(error, sigma)| *error <= CONE_ERROR_SIGMA_GATE * sigma);
        ensure(within_gate, detail)?;
        let pinpointed = outcome.host_log_records().iter().any(|message| matches!(message, FieldMessage::BirdEntityUpdate(update) if update.state == BirdEntityState::Pinpointed));
        ensure(!pinpointed, || "a two-phone couple must never pinpoint".to_string())?;
        Ok(detail())
    })())
}

/// σ honesty over `seeds` in `mode`: the fraction of logged bearings whose
/// cone error is within 2σ must reach `MINIMUM_WITHIN_SIGMA_HONESTY_FRACTION`.
/// Onset frames of one call are correlated (shared path, shared cycle slip),
/// so this is checked across seeds, not per call.
pub fn couple_bearing_sigma_honesty(seeds: &[u64], mode: AcousticMode) -> Result<String, String> {
    let mut within = 0usize;
    let mut total = 0usize;
    let mut worst = Vec::new();
    for &seed in seeds {
        let mut spec = couple_bearing_spec();
        spec.acoustic_mode = mode;
        let outcome = run_checked(spec, seed)?;
        let metrics = couple_bearing_metrics(&outcome);
        for (index, (error, sigma)) in metrics.cone_errors_rad.iter().zip(&metrics.cone_sigmas_rad).enumerate() {
            total += 1;
            if *error <= SIGMA_HONESTY_MULTIPLE * sigma {
                within += 1;
            } else {
                worst.push(format!("seed {seed} bearing {index}: error {:.2}° σ {:.2}°", error.to_degrees(), sigma.to_degrees()));
            }
        }
    }
    let fraction = within as f64 / total.max(1) as f64;
    let summary = format!("{within}/{total} bearings within {SIGMA_HONESTY_MULTIPLE}σ ({fraction:.3}); outside: {worst:?}");
    ensure(total > 0 && fraction >= MINIMUM_WITHIN_SIGMA_HONESTY_FRACTION, || summary.clone())?;
    Ok(summary)
}

//! Three point nodes in `run_math`: SRP degrades below four channels
//! (`srp_phat_degraded_partial_array`) but still measures the admitted pair
//! TDOAs, which the height-constrained solve turns into a horizontal fix, a
//! bearing or a heard outcome (`minimappr_core::height_constrained`).
//!
//! Applied after the (possibly shared) SRP evaluation: the solve is
//! deterministic on that evaluation's pairs, so a covering render repeating
//! its event's solve republishes the same outcome.

use minimappr_core::height_constrained::localization::{
    height_constrained_localization, PointNodeChannels,
};
use minimappr_core::height_constrained::solve::HeightConstrainedHorizontalOutcome;
use serde_json::{json, Value};
use tracing::warn;

use crate::{dsp_worker::ComputePayload, srp_phat::SrpPhatEvaluation};

/// The SRP outcome a three-channel solve resolves to (`minimappr_core::srp_phat`).
const SRP_PARTIAL_ARRAY_OUTCOME: &str = "srp_phat_degraded_partial_array";

/// Whether `payload` runs its solve as three point nodes (flag on, three
/// solve sensors on three distinct nodes).
pub(super) fn payload_admits_three_point_nodes(payload: &ComputePayload) -> bool {
    payload
        .config
        .localization_solve
        .height_constrained
        .admits_three_point_nodes(&payload.sensor_layout)
}

/// `evaluation` with its partial-array outcome replaced by the
/// height-constrained one, plus the manifest's `height_constraint` record.
/// Anything else passes through untouched (flag off is byte-identical).
pub(super) fn resolve_three_point_node_solve(
    payload: &ComputePayload,
    evaluation: SrpPhatEvaluation,
) -> (SrpPhatEvaluation, Option<Value>) {
    if evaluation.localization.resolved_algorithm != SRP_PARTIAL_ARRAY_OUTCOME
        || !payload_admits_three_point_nodes(payload)
    {
        return (evaluation, None);
    }
    let sensor_count = payload.sensor_layout.sensor_count();
    let clocks = payload.pair_admission.channel_clock_offsets();
    // The admission always states a node clock (an unreported one gets
    // `localization_clock_unknown_uncertainty_seconds`, a stated policy).
    let clock_offset_std_s: Vec<Option<f64>> = (0..sensor_count)
        .map(|channel| Some(clocks.clock_offset_std_seconds[clocks.clock_index_by_channel[channel]]))
        .collect();
    // Unlike SRP (which reads an unstated accuracy as 0), this solve refuses a
    // node with no surveyed accuracy: a zero error would overclaim the fix.
    let position_std_m: Vec<Option<f64>> = payload
        .sensor_layout
        .sensors
        .iter()
        .map(|sensor| sensor.position_std_m)
        .collect();
    let pair_clock_offset_std_s = |channel_a: usize, channel_b: usize| {
        Some(payload.pair_admission.pair_timing_uncertainty_seconds(channel_a, channel_b))
    };
    let channels = PointNodeChannels {
        solve_channels: payload.pair_admission.solve_sensor_indices(),
        positions_m: payload.sensor_layout.positions_m.as_slice(),
        clock_offset_std_s: &clock_offset_std_s,
        position_std_m: &position_std_m,
        pair_clock_offset_std_s: &pair_clock_offset_std_s,
    };
    // One interpolated sample: the timing floor the Python re-solve assumes
    // (`pair_timing_uncertainty.solver_reference_time_std_seconds`).
    let reference_time_std_s =
        1.0 / (f64::from(payload.sr) * payload.config.gcc_phat_interp_factor.max(1) as f64);
    let solver_config = payload.config.localization_solve.height_constrained.solver_config(
        payload.config.localization_far_field_max_range_m,
        payload.config.localization_far_field_default_range_m,
    );
    match height_constrained_localization(
        &evaluation.pair_tdoas,
        &channels,
        reference_time_std_s,
        payload.effective_sound_speed_mps,
        &solver_config,
    ) {
        Ok(solved) => {
            let record = height_constraint_record(&solved.outcome, solved.gdop);
            (
                SrpPhatEvaluation {
                    localization: solved.localization,
                    pair_tdoas: evaluation.pair_tdoas,
                },
                Some(record),
            )
        }
        Err(error) => {
            // A dropped node (fewer than three solve sensors), an unstated
            // surveyed accuracy or contradictory clocks: no claim. The
            // partial-array outcome (a funnel drop reason) stands.
            warn!(solve_id = %payload.solve_id, error = ?error, "height-constrained solve rejected its inputs");
            (evaluation, None)
        }
    }
}

/// Same keys as the Python `height_constrained_feature_record`, stored on the
/// detection's `feature_summary["localization_height_constraint"]`.
pub(crate) fn height_constraint_record(outcome: &HeightConstrainedHorizontalOutcome, gdop: Option<f64>) -> Value {
    json!({
        "outcome": outcome.kind.as_str(),
        "reason": outcome.reason.as_str(),
        "height_assumption": {
            "reference": "site_frame_z",
            "source_z_min_m": outcome.source_z_min_m,
            "source_z_max_m": outcome.source_z_max_m,
            "plane_z_m": outcome.plane_z_m,
        },
        "centroid_xy_m": outcome.centroid_xy_m,
        "horizontal_covariance_m2": outcome.horizontal_covariance_m2,
        "range_m": outcome.range_m,
        "radial_std_m": outcome.radial_std_m,
        "azimuth_deg": outcome.azimuth_rad.map(f64::to_degrees),
        "azimuth_std_deg": outcome.azimuth_std_rad.map(f64::to_degrees),
        "closure_chi2": outcome.closure_chi2,
        "gdop": gdop.filter(|value| value.is_finite()),
        "alternative_positions_m": outcome.alternative_positions_m,
    })
}

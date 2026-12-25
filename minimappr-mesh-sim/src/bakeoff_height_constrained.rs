//! The C2 three-point-node fallback as the production candidate would run it
//! with `localization_height_constrained_enabled` on: when the re-solve has
//! too few sensors (exactly three point nodes), the height-constrained
//! horizontal solve runs on the sidecar's pair TDOAs
//! (`actors/dsp_compute_height_constrained.rs`). Off by default so both
//! settings profiles reproduce the recorded primary numbers.

use minimappr_core::height_constrained::geometry::HeightConstrainedSolverConfig;
use minimappr_core::height_constrained::localization::{height_constrained_localization, PointNodeChannels};
use minimappr_core::srp_phat::SrpPhatEvaluation;
use minimappr_core::tdoa_solver::measurement_types::normalized_pair_quality;

use crate::bakeoff_candidate_fix::CandidateFix;
use crate::bakeoff_config::{HeightConstrainedCandidateSettings, ProductionCandidateConfig};
use crate::bakeoff_scenes::BakeoffScene;

/// The solve takes exactly three distinct point nodes.
const THREE_POINT_NODES: usize = 3;

/// `None` when the setting is off, the scene is not three nodes, the inputs
/// are refused, or the outcome is only "heard" (the harness scores no fix).
pub fn height_constrained_fix(
    scene: &BakeoffScene,
    evaluation: &SrpPhatEvaluation,
    config: &ProductionCandidateConfig,
    settings: &HeightConstrainedCandidateSettings,
) -> Option<CandidateFix> {
    if !settings.enabled || scene.nodes.len() != THREE_POINT_NODES {
        return None;
    }
    let solve_channels: Vec<usize> = (0..THREE_POINT_NODES).collect();
    let positions_m: Vec<[f32; 3]> = scene.nodes.iter().map(|node| node.measured_position_m.map(|value| value as f32)).collect();
    let clock_offset_std_s: Vec<Option<f64>> = scene.nodes.iter().map(|node| Some(node.clock_class.declared_offset_std_s())).collect();
    let position_std_m: Vec<Option<f64>> = scene.nodes.iter().map(|node| Some(node.stated_position_std_m)).collect();
    // Every node states its clock, so the pair closure is never consulted.
    let no_pair_clock = |_: usize, _: usize| None;
    let channels = PointNodeChannels {
        solve_channels: &solve_channels,
        positions_m: &positions_m,
        clock_offset_std_s: &clock_offset_std_s,
        position_std_m: &position_std_m,
        pair_clock_offset_std_s: &no_pair_clock,
    };
    let solver_config = HeightConstrainedSolverConfig::with_defaults(
        settings.source_z_band_m[0],
        settings.source_z_band_m[1],
        settings.max_radial_std_fraction,
        settings.max_bearing_std_deg.to_radians(),
        f64::from(config.far_field_max_range_m),
        config.far_field_default_range_m,
    );
    let reference_time_std_s = 1.0 / f64::from(scene.sample_rate_hz * config.interpolation_factor.max(1));
    let mut pair_tdoas = evaluation.pair_tdoas.clone();
    for pair in &mut pair_tdoas {
        let pair_quality = normalized_pair_quality(f64::from(pair.tdoa.confidence));
        pair.tdoa.confidence = config.measurement_quality(pair_quality) as f32;
    }
    let solved = height_constrained_localization(
        &pair_tdoas,
        &channels,
        reference_time_std_s,
        scene.sound_speed_mps as f32,
        &solver_config,
    )
    .ok()?;
    let localization = solved.localization;
    Some(CandidateFix {
        position_m: localization.position_m?.map(f64::from),
        covariance_m2: localization.position_covariance_m2.map(|matrix| matrix.map(|row| row.map(f64::from))),
        range_projection_mode: localization.range_projection_mode,
        attribution_cues: Vec::new(),
    })
}

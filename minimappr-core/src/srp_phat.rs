//! SRP-PHAT direction search over one rigid microphone array.
//!
//! Inputs are indexed by buffer channel id: `windows[ch]` is the sample window
//! of channel `ch` and `mic_positions_m[ch]` its position in metres in the
//! array's own frame (any consistent right-handed frame; outputs are in the
//! same frame). `active_channels` selects the channels to use and must belong
//! to one connected array (one reference fit, centroid and grid).
//!
//! The result's `steering_direction` is a unit vector from the centroid of the
//! active mics toward the source (zero vector when degraded). `position_m` is
//! `Some` only when a solve ran, which needs at least 4 active channels;
//! fewer yields a degraded result (`resolved_algorithm` starts with
//! `srp_phat_degraded_`, `confidence` 0). `confidence` is in `[0, 1]`: a
//! blend of TDOA fit residual, GCC-PHAT peak strength and SRP contrast,
//! scaled down when range is poorly observable and capped per range
//! projection mode.
//!
//! Despite the `tetrahedral` in the entry-point names, any mic geometry of
//! four or more channels is accepted; geometry is not validated (coincident or
//! collinear layouts are not rejected up front). Planar arrays leave an up/down
//! mirror ambiguity; see [`HalfSpace`]. For several separated nodes with their own
//! clocks, prefer [`crate::srp_layout`].

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::{
    gcc_phat::{
        dominant_frequency_hz, normalize_band_hz, pair_max_tau_s, GccPhatCorrelation, PairTdoa,
    },
    localization_band_policy::{ChannelPairFrontEnds, LocalizationBandPolicy, PairFrontEnd},
    range_projection::{
        bearing_cone_radial_std_m, channels_span_single_array, confidence_cap_for_mode,
        far_field_bearing_mode, range_observability_cap_for_mode, RANGE_ASYMPTOTIC,
        RANGE_BEARING_PROJECTED, RANGE_BOUNDARY, RANGE_REFINED,
    },
};

#[path = "srp_phat_clock_covariance.rs"]
mod srp_phat_clock_covariance;
#[path = "srp_phat_pair_spectra.rs"]
mod srp_phat_pair_spectra;
#[path = "srp_phat_plane_mirror_covariance.rs"]
mod srp_phat_plane_mirror_covariance;
#[path = "srp_phat_pair_weights.rs"]
mod srp_phat_pair_weights;
pub use crate::tdoa_node_position_covariance::SensorNodePositionStd;
use crate::tdoa_node_position_covariance::{node_position_error_covariance_m2, WeightedTdoaRow};
use crate::pair_search_window::{ChannelPairClockMargins, CrossNodeClockSearchMargin};
use srp_phat_clock_covariance::clock_offset_position_covariance_m2;
pub use srp_phat_clock_covariance::ChannelClockOffsets;
use srp_phat_pair_spectra::{pair_phat_correlation, FullWindowSpectra};
use srp_phat_plane_mirror_covariance::{srp_plane_mirror_covariance_m2, SrpMirrorInputs};
pub use srp_phat_pair_weights::ChannelPairWeight;
use srp_phat_pair_weights::{resolved_pair_weight, WeightedMeanSquare};

const EPSILON: f32 = 1e-9;
const FAR_FIELD_RANGE_CONVERGENCE_TOLERANCE_M: f32 = 0.05;

/// Coplanar-array up/down constraint. A planar array's TDOA geometry is
/// mirror-symmetric across its own plane, so without an external constraint
/// the near-field grid search wastes half its points (and the solver is
/// ambiguous) on the side of the array nothing can physically occupy. Only
/// the z-axis case (a horizontal array plane) is implemented; a pitched or
/// rolled planar array would need its rotated normal, not the raw z-axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HalfSpace {
    Upper,
    Lower,
    #[default]
    None,
}

impl HalfSpace {
    pub fn from_wire_str(value: &str) -> Self {
        match value {
            "upper" => HalfSpace::Upper,
            "lower" => HalfSpace::Lower,
            _ => HalfSpace::None,
        }
    }
}

/// Reference-channel RMS that always counts as energy to localize; dead or
/// muted channels fall below it.
pub const DEFAULT_ABSOLUTE_REFERENCE_CHANNEL_RMS: f32 = 1.0e-4;
const DECIBELS_PER_AMPLITUDE_DECADE: f32 = 20.0;

/// `relative_db` above a tracked noise floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseFloorRelativeReference {
    pub noise_floor_rms: f32,
    pub relative_db: f32,
}

/// The solver's "is there any energy to localize" floor: the loudest active
/// channel must clear the absolute level OR stand `relative_db` over the
/// solving nodes' noise floor, whichever is lower.
///
/// Why both: the fixed level alone rejected faint far events the
/// noise-floor-relative trigger admits on a quiet site (1e-4 sits above a
/// quiet node's whole floor). The relative level alone would reject a loud
/// sustained source (a hovering drone) once the floor tracker had risen to
/// it, so the absolute level keeps every window it accepted before.
///
/// Energy-floor dilution: judging the whole window's RMS dilutes a short event
/// in a long solve span (a km-wide cross-node span lasts seconds) by
/// `10 log10(span / event)` dB (17 dB for 30 ms in 1.5 s), below a floor the
/// event itself clears by far. With `reference_level_short_block_seconds` the
/// level is the reference channel's loudest block of that length, which does
/// not depend on the span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverReferenceChannelFloor {
    pub absolute_rms: f32,
    /// `None` for callers with no noise-floor tracker (offline tools, tests).
    pub noise_floor_relative: Option<NoiseFloorRelativeReference>,
    /// `Some(seconds)`: judge the loudest block of this length instead of the
    /// whole-window RMS. `None` (default): whole window, as before.
    pub reference_level_short_block_seconds: Option<f64>,
}

impl Default for SolverReferenceChannelFloor {
    fn default() -> Self {
        Self {
            absolute_rms: DEFAULT_ABSOLUTE_REFERENCE_CHANNEL_RMS,
            noise_floor_relative: None,
            reference_level_short_block_seconds: None,
        }
    }
}

impl SolverReferenceChannelFloor {
    /// The level of the reference channel's window this floor judges.
    pub fn reference_level_rms(self, window: &[f32], sample_rate_hz: u32) -> f32 {
        match self.reference_level_short_block_seconds {
            None => window_rms(window),
            Some(block_seconds) => crate::stage1::noise_floor_relative_trigger::peak_short_block_rms(
                &[window],
                f64::from(sample_rate_hz),
                block_seconds,
            ) as f32,
        }
    }

    pub fn minimum_reference_rms(self) -> f32 {
        match self.noise_floor_relative {
            None => self.absolute_rms,
            Some(relative) => {
                let relative_rms = relative.noise_floor_rms
                    * 10f32.powf(relative.relative_db / DECIBELS_PER_AMPLITUDE_DECADE);
                relative_rms.min(self.absolute_rms)
            }
        }
    }

    /// Written as "not above" so a NaN level, or digital silence against a
    /// zero floor, is rejected rather than slipping through a `<` comparison.
    pub fn rejects(self, reference_rms: f32) -> bool {
        !(reference_rms > self.minimum_reference_rms())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SrpPhatConfig {
    /// Per-pair GCC-PHAT band and taper (intra-array vs cross-node).
    pub band_policy: LocalizationBandPolicy,
    pub grid_resolution_m: f32,
    pub search_padding_m: f32,
    pub interp_factor: usize,
    pub max_grid_points: usize,
    /// Level the loudest active channel must reach before the solve runs.
    pub reference_channel_floor: SolverReferenceChannelFloor,
    pub far_field_default_range_m: f32,
    pub far_field_max_range_m: f32,
    /// Amplitude/SNR-informed range prior. When `Some`, overrides
    /// `far_field_default_range_m` as the projection distance for unobservable-range
    /// solves. `range_prior_std_m` (if `Some`) is the prior radial std in metres,
    /// used directly as one term in [`bearing_cone_radial_std_m`]; otherwise the
    /// projection distance itself is used.
    /// Both `None` (the default) reproduces the fixed-prior behaviour exactly.
    pub range_prior_m: Option<f32>,
    pub range_prior_std_m: Option<f32>,
    /// Coplanar array up/down constraint; `HalfSpace::None` (default) leaves
    /// the search unconstrained.
    pub half_space: HalfSpace,
    /// Cross-clock pairs search this far past `baseline / c`
    /// (`pair_search_window`); applied only with `channel_clock_offsets`.
    pub cross_node_clock_search_margin: CrossNodeClockSearchMargin,
}

impl Default for SrpPhatConfig {
    fn default() -> Self {
        Self {
            band_policy: LocalizationBandPolicy::default(),
            grid_resolution_m: 0.5,
            search_padding_m: 2.0,
            interp_factor: 4,
            max_grid_points: 60_000,
            reference_channel_floor: SolverReferenceChannelFloor::default(),
            far_field_default_range_m: 50.0,
            far_field_max_range_m: 250.0,
            range_prior_m: None,
            range_prior_std_m: None,
            half_space: HalfSpace::None,
            cross_node_clock_search_margin: CrossNodeClockSearchMargin::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SrpPhatLocalization {
    pub attempted_algorithm: String,
    /// `"srp_phat"` on success, else the `srp_phat_degraded_*` reason.
    pub resolved_algorithm: String,
    /// Unit vector from the active-mic centroid toward the source; zero when degraded.
    pub steering_direction: [f32; 3],
    pub position_m: Option<[f32; 3]>,
    pub position_covariance_m2: Option<[[f32; 3]; 3]>,
    pub range_observability: Option<f32>,
    pub range_projection_mode: Option<String>,
    /// In `[0, 1]`; 0 when degraded.
    pub confidence: f32,
    pub residual_rms_seconds: f32,
    pub sound_speed_mps: f32,
    /// Power-weighted mean frequency (Hz) of the reference channel; lets a
    /// caller widen lateral covariance for low-frequency signals (angular
    /// resolution falls with wavelength).
    #[serde(default)]
    pub dominant_frequency_hz: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct SrpPhatEvaluation {
    pub localization: SrpPhatLocalization,
    pub pair_tdoas: Vec<PairTdoa>,
}

#[derive(Clone, Debug)]
struct PairObservation {
    ch_a: usize,
    ch_b: usize,
    correlation: GccPhatCorrelation,
    front_end: PairFrontEnd,
    /// Multiplicative least-squares / SRP weight (`ChannelPairWeight`); 1.0
    /// leaves every float op of the unweighted solve unchanged.
    weight: f32,
}

#[derive(Clone, Copy, Debug)]
struct LocalizationCandidate {
    position_m: [f32; 3],
    steering_direction: [f32; 3],
    position_covariance_m2: [[f32; 3]; 3],
    range_observability: Option<f32>,
    range_projection_mode: Option<&'static str>,
    /// Far-field cone covariance (tight laterally, wide radially) around a
    /// well-observed bearing: its tiny range observability must not scale
    /// the bearing's confidence down.
    bearing_cone_covariance: bool,
    is_boundary_clamped: bool,
    timing_resolution_seconds: f32,
    residual_rms_seconds: f32,
    contrast_score: f32,
}

#[derive(Clone, Copy, Debug)]
struct FarFieldRangeEstimate {
    position_m: [f32; 3],
    radius_m: f32,
    radial_std_m: f32,
    range_observability: f32,
    residual_rms_seconds: f32,
    range_projection_mode: &'static str,
}

/// Whether a solve may correlate channels `(ch_a, ch_b)` (buffer indices,
/// `ch_a < ch_b`). The caller decides (e.g. baseline, window coverage, shared
/// clock timeline); `None` admits every pair among the active channels.
pub type AdmittedChannelPairFilter<'a> = &'a dyn Fn(usize, usize) -> bool;

/// What a multi-node solve knows beyond the windows: which pairs it may
/// correlate, and how each channel's clock is timed. Both `None` reproduce
/// the single-clock, every-pair solve.
#[derive(Clone, Copy, Default)]
pub struct SolveChannelConstraints<'a> {
    pub admitted_pair_filter: Option<AdmittedChannelPairFilter<'a>>,
    /// Adds the clock offsets' effect on the solved position to its covariance.
    pub channel_clock_offsets: Option<ChannelClockOffsets<'a>>,
    /// Adds the nodes' stated position errors (indexed by buffer channel) the
    /// same way: a node's rigid offset moves all of its TDOAs together.
    pub channel_node_position_std: Option<SensorNodePositionStd<'a>>,
    /// Which rigid array (node) each buffer channel is on, so intra-array and
    /// cross-node pairs get their own band and taper. `None` puts every
    /// channel on one array.
    pub array_index_by_channel: Option<&'a [usize]>,
    /// Per-pair weight (e.g. window coverage or clock uncertainty) on
    /// the SRP grid sum, the reference-TDOA fit and the covariance rows.
    /// `None` weights every pair 1.0.
    pub pair_weight: Option<ChannelPairWeight<'a>>,
}

/// Every pair among `active_channels` (see
/// [`estimate_tetrahedral_steering_with_pair_filter`]).
pub fn estimate_tetrahedral_steering(
    windows: &[Vec<f32>],
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
) -> SrpPhatEvaluation {
    estimate_tetrahedral_steering_with_pair_filter(
        windows,
        active_channels,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        config,
        None,
    )
}

/// SRP-PHAT solve over the admitted pairs only: a rejected pair is never
/// correlated, so it reaches neither the SRP grid, the reference TDOAs, the
/// covariance nor the published `pair_tdoas`.
pub fn estimate_tetrahedral_steering_with_pair_filter(
    windows: &[Vec<f32>],
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
    admitted_pair_filter: Option<AdmittedChannelPairFilter<'_>>,
) -> SrpPhatEvaluation {
    estimate_tetrahedral_steering_with_solve_constraints(
        windows,
        active_channels,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        config,
        SolveChannelConstraints {
            admitted_pair_filter,
            ..SolveChannelConstraints::default()
        },
    )
}

/// The admitted-pair solve, with the clock offsets of `constraints` carried
/// into the published position covariance. `active_channels` must be one
/// connected array: the reference fit, centroid, aperture and grid all
/// assume it.
pub fn estimate_tetrahedral_steering_with_solve_constraints(
    windows: &[Vec<f32>],
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
    constraints: SolveChannelConstraints<'_>,
) -> SrpPhatEvaluation {
    if !channel_layout_is_valid(
        windows.len(),
        mic_positions_m.len(),
        active_channels,
        constraints.array_index_by_channel,
    ) {
        return SrpPhatEvaluation {
            localization: degraded_localization(
                "srp_phat_degraded_invalid_channel_layout",
                sound_speed_mps,
            ),
            pair_tdoas: Vec::new(),
        };
    }
    let admitted_pair_filter = constraints.admitted_pair_filter;
    let mut ordered_channels = active_channels.to_vec();
    ordered_channels.sort_unstable();

    let pair_front_ends = ChannelPairFrontEnds::resolve(
        config.band_policy,
        &ordered_channels,
        mic_positions_m,
        constraints.array_index_by_channel,
        sound_speed_mps,
    );
    let pair_observations = build_admitted_pair_observations(
        windows,
        &ordered_channels,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        &pair_front_ends,
        config.interp_factor,
        admitted_pair_filter,
        constraints.pair_weight,
        ChannelPairClockMargins {
            clocks: constraints.channel_clock_offsets,
            margin: config.cross_node_clock_search_margin,
        },
    );
    let pair_tdoas = pair_observations
        .iter()
        .map(|pair| PairTdoa {
            ch_a: pair.ch_a,
            ch_b: pair.ch_b,
            tdoa: pair.correlation.tdoa.clone(),
            band_hz: normalize_band_hz(Some(pair.front_end.band_hz), sample_rate_hz),
            window_taper_fraction: pair.front_end.taper_fraction,
        })
        .collect::<Vec<_>>();

    if ordered_channels.len() < 4 {
        return SrpPhatEvaluation {
            localization: degraded_localization("srp_phat_degraded_partial_array", sound_speed_mps),
            pair_tdoas,
        };
    }

    // The reference TDOAs only exist for admitted pairs, so the channel with
    // the most admitted partners anchors the fit (loudest among equals). With
    // every pair admitted the counts tie and this is the loudest channel.
    let admitted_partner_count = |channel: usize| {
        pair_observations
            .iter()
            .filter(|pair| pair.ch_a == channel || pair.ch_b == channel)
            .count()
    };
    let reference_channel = ordered_channels
        .iter()
        .copied()
        .max_by(|left, right| {
            admitted_partner_count(*left)
                .cmp(&admitted_partner_count(*right))
                .then_with(|| {
                    window_rms(&windows[*left])
                        .partial_cmp(&window_rms(&windows[*right]))
                        .unwrap_or(Ordering::Equal)
                })
        })
        .unwrap_or(ordered_channels[0]);
    let reference_rms = config
        .reference_channel_floor
        .reference_level_rms(&windows[reference_channel], sample_rate_hz);
    if config.reference_channel_floor.rejects(reference_rms) {
        return SrpPhatEvaluation {
            localization: degraded_localization("srp_phat_degraded_low_energy", sound_speed_mps),
            pair_tdoas,
        };
    }
    let reference_dominant_frequency_hz =
        dominant_frequency_hz(&windows[reference_channel], sample_rate_hz);

    let measured_tdoa = build_reference_measurements(reference_channel, &pair_observations);
    if measured_tdoa.len() < 3 {
        return SrpPhatEvaluation {
            localization: degraded_localization(
                "srp_phat_degraded_no_reference_pairs",
                sound_speed_mps,
            ),
            pair_tdoas,
        };
    }

    let peak_score = measured_tdoa
        .iter()
        .map(|measurement| measurement.peak_value)
        .sum::<f32>()
        / measured_tdoa.len() as f32;
    let initial_near_field_candidate = near_field_candidate(
        &ordered_channels,
        &pair_observations,
        reference_channel,
        &measured_tdoa,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        config,
        false,
    );
    let far_field_candidate = far_field_candidate(
        &ordered_channels,
        reference_channel,
        &measured_tdoa,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        config,
        channels_span_single_array(&ordered_channels, constraints.array_index_by_channel),
    );
    let near_field_candidate = match (initial_near_field_candidate, far_field_candidate) {
        (Some(near), Some(far))
            if near.is_boundary_clamped
                && near.residual_rms_seconds.is_finite()
                && far.residual_rms_seconds.is_finite()
                && far.residual_rms_seconds <= (near.residual_rms_seconds * 0.8) =>
        {
            Some(
                near_field_candidate(
                    &ordered_channels,
                    &pair_observations,
                    reference_channel,
                    &measured_tdoa,
                    mic_positions_m,
                    sample_rate_hz,
                    sound_speed_mps,
                    config,
                    true,
                )
                .unwrap_or(near),
            )
        }
        (candidate, _) => candidate,
    };
    let selected_candidate = select_candidate(
        near_field_candidate,
        far_field_candidate,
        centroid(&ordered_channels, mic_positions_m),
    );
    let Some(candidate) = selected_candidate else {
        return SrpPhatEvaluation {
            localization: degraded_localization("srp_phat_degraded_empty_grid", sound_speed_mps),
            pair_tdoas,
        };
    };
    if candidate.contrast_score <= EPSILON && peak_score <= EPSILON {
        return SrpPhatEvaluation {
            localization: degraded_localization("srp_phat_degraded_no_srp_peak", sound_speed_mps),
            pair_tdoas,
        };
    }

    let tau_scale = measured_tdoa
        .iter()
        .map(|measurement| measurement.tdoa_seconds.abs())
        .fold(1.0e-5_f32, f32::max);
    let (confidence, range_observability) =
        candidate_confidence_and_observability(&candidate, peak_score, tau_scale);
    let mut position_covariance_m2 = candidate.position_covariance_m2;
    if let Some(clock_covariance_m2) = constraints.channel_clock_offsets.and_then(|clocks| {
        clock_offset_position_covariance_m2(
            candidate.position_m,
            reference_channel,
            &measured_tdoa,
            mic_positions_m,
            sound_speed_mps,
            clocks,
        )
    }) {
        add_covariance_term(&mut position_covariance_m2, clock_covariance_m2);
    }
    if let Some(node_position_covariance_m2) =
        constraints.channel_node_position_std.and_then(|nodes| {
            reference_tdoa_node_position_covariance_m2(
                candidate.position_m,
                reference_channel,
                &measured_tdoa,
                mic_positions_m,
                sound_speed_mps,
                nodes,
            )
        })
    {
        add_covariance_term(&mut position_covariance_m2, node_position_covariance_m2);
    }
    // After observability, like the terms above. The mirror widens the error
    // along the reflection (the plane normal: height for a level layout, tilted
    // with the plane). A half-space constraint (D7) already picks the side, so
    // the twin it rules out is not added back.
    let mirror_covariance_m2 = if config.half_space == HalfSpace::None {
        srp_plane_mirror_covariance_m2(&SrpMirrorInputs {
            position_m: candidate.position_m,
            reference_channel,
            measurements: &measured_tdoa,
            mic_positions_m,
            sound_speed_mps,
            measurement_time_std_s: f64::from(candidate.residual_rms_seconds.max(1.0 / sample_rate_hz.max(1) as f32)),
            clocks: constraints.channel_clock_offsets,
            nodes: constraints.channel_node_position_std,
        })
    } else {
        None
    };
    if let Some(mirror_covariance_m2) = mirror_covariance_m2 {
        add_covariance_term(&mut position_covariance_m2, mirror_covariance_m2);
    }

    SrpPhatEvaluation {
        localization: SrpPhatLocalization {
            attempted_algorithm: "srp_phat".to_string(),
            resolved_algorithm: "srp_phat".to_string(),
            steering_direction: candidate.steering_direction,
            position_m: Some(candidate.position_m),
            position_covariance_m2: Some(position_covariance_m2),
            range_observability,
            range_projection_mode: candidate.range_projection_mode.map(str::to_string),
            confidence,
            residual_rms_seconds: candidate.residual_rms_seconds,
            sound_speed_mps,
            dominant_frequency_hz: Some(reference_dominant_frequency_hz),
        },
        pair_tdoas,
    }
}

/// Fold a solved candidate's fit/peak/contrast scores into a final confidence and
/// a (possibly capped) range observability, applying the per-mode caps from
/// `range_projection.rs`.
fn candidate_confidence_and_observability(
    candidate: &LocalizationCandidate,
    peak_score: f32,
    tau_scale: f32,
) -> (f32, Option<f32>) {
    let fit_score = (1.0 - (candidate.residual_rms_seconds / tau_scale)).clamp(0.0, 1.0);
    let mode = candidate.range_projection_mode;
    let base_confidence = (0.6 * fit_score)
        + (0.25 * peak_score.clamp(0.0, 1.0))
        + (0.15 * candidate.contrast_score.clamp(0.0, 1.0));
    // Mirror Python's `obs_factor = 1.0` branch (cartesian_tdoa.py:522-528): a
    // bearing-projected result has an intentionally huge radial eigenvalue, so its
    // range_observability is artificially tiny and must NOT penalise the
    // well-observed bearing. Every other mode still attenuates by observability.
    let mut confidence = if candidate.bearing_cone_covariance {
        base_confidence
    } else {
        base_confidence
            * candidate
                .range_observability
                .unwrap_or(1.0)
                .clamp(0.35, 1.0)
    };
    // Apply the canonical per-mode confidence cap (idempotent with the Python
    // ingest-seam haircut).
    if let Some(cap) = confidence_cap_for_mode(mode) {
        confidence = confidence.min(cap);
    }
    let range_observability = match (
        candidate.range_observability,
        range_observability_cap_for_mode(mode),
    ) {
        (Some(obs), Some(cap)) => Some(obs.min(cap)),
        (obs, _) => obs,
    };
    (confidence, range_observability)
}

/// The node-position term over the solve's reference TDOAs: the Gauss-Newton
/// refinement fits `arrival(ch) - arrival(reference)` with each pair's weight.
fn reference_tdoa_node_position_covariance_m2(
    position_m: [f32; 3],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sound_speed_mps: f32,
    nodes: SensorNodePositionStd<'_>,
) -> Option<[[f32; 3]; 3]> {
    let rows: Vec<WeightedTdoaRow> = measurements
        .iter()
        .map(|measurement| WeightedTdoaRow {
            sensor_a: measurement.channel_index,
            sensor_b: reference_channel,
            weight: f64::from(measurement.weight),
        })
        .collect();
    let sensor_positions_m: Vec<[f64; 3]> = mic_positions_m
        .iter()
        .map(|position| position.map(f64::from))
        .collect();
    node_position_error_covariance_m2(
        position_m.map(f64::from),
        &sensor_positions_m,
        &rows,
        [[0.0; 3]; 3],
        f64::from(sound_speed_mps),
        nodes,
    )
    .map(|covariance| covariance.map(|row| row.map(|value| value as f32)))
}

fn add_covariance_term(covariance_m2: &mut [[f32; 3]; 3], term_m2: [[f32; 3]; 3]) {
    for (row, term_row) in covariance_m2.iter_mut().zip(term_m2) {
        for (value, term_value) in row.iter_mut().zip(term_row) {
            *value += term_value;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ReferenceMeasurement {
    channel_index: usize,
    tdoa_seconds: f32,
    peak_value: f32,
    /// The pair's `PairObservation::weight`.
    weight: f32,
}

/// Every active channel id must index `windows`, `mic_positions_m` and (when
/// given) `array_index_by_channel`; checked once so the solve can index freely.
fn channel_layout_is_valid(
    window_count: usize,
    mic_position_count: usize,
    active_channels: &[usize],
    array_index_by_channel: Option<&[usize]>,
) -> bool {
    let addressable_channel_count = window_count
        .min(mic_position_count)
        .min(array_index_by_channel.map_or(usize::MAX, <[usize]>::len));
    active_channels
        .iter()
        .all(|&channel| channel < addressable_channel_count)
}

fn degraded_localization(resolved_algorithm: &str, sound_speed_mps: f32) -> SrpPhatLocalization {
    SrpPhatLocalization {
        attempted_algorithm: "srp_phat".to_string(),
        resolved_algorithm: resolved_algorithm.to_string(),
        steering_direction: [0.0, 0.0, 0.0],
        position_m: None,
        position_covariance_m2: None,
        range_observability: None,
        range_projection_mode: None,
        confidence: 0.0,
        residual_rms_seconds: f32::INFINITY,
        sound_speed_mps,
        dominant_frequency_hz: None,
    }
}

#[cfg(test)]
fn build_pair_observations(
    windows: &[Vec<f32>],
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    band_policy: LocalizationBandPolicy,
    interp_factor: usize,
) -> Vec<PairObservation> {
    let pair_front_ends = ChannelPairFrontEnds::resolve(
        band_policy,
        active_channels,
        mic_positions_m,
        None,
        sound_speed_mps,
    );
    build_admitted_pair_observations(
        windows,
        active_channels,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        &pair_front_ends,
        interp_factor,
        None,
        None,
        ChannelPairClockMargins {
            clocks: None,
            margin: CrossNodeClockSearchMargin::default(),
        },
    )
}

fn build_admitted_pair_observations(
    windows: &[Vec<f32>],
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    pair_front_ends: &ChannelPairFrontEnds,
    interp_factor: usize,
    admitted_pair_filter: Option<AdmittedChannelPairFilter<'_>>,
    pair_weight: Option<ChannelPairWeight<'_>>,
    pair_clock_margins: ChannelPairClockMargins<'_>,
) -> Vec<PairObservation> {
    let mut pairs = Vec::new();
    let mut full_window_spectra = FullWindowSpectra::new(windows.len());
    for (left_index, &ch_a) in active_channels.iter().enumerate() {
        for &ch_b in &active_channels[left_index + 1..] {
            if admitted_pair_filter.is_some_and(|admits_pair| !admits_pair(ch_a, ch_b)) {
                continue;
            }
            if !pair_front_ends.pair_has_valid_band(ch_a, ch_b) {
                continue;
            }
            let max_tau_s = pair_max_tau_s(
                mic_positions_m[ch_a],
                mic_positions_m[ch_b],
                sample_rate_hz,
                sound_speed_mps,
                pair_clock_margins.seconds(ch_a, ch_b),
            );
            let front_end = pair_front_ends.pair_front_end(ch_a, ch_b);
            let correlation = pair_phat_correlation(
                windows,
                &mut full_window_spectra,
                ch_a,
                ch_b,
                sample_rate_hz,
                max_tau_s,
                front_end,
                interp_factor,
            );
            pairs.push(PairObservation {
                ch_a,
                ch_b,
                correlation,
                front_end,
                weight: resolved_pair_weight(pair_weight, ch_a, ch_b),
            });
        }
    }
    pairs
}

fn build_reference_measurements(
    reference_channel: usize,
    pair_observations: &[PairObservation],
) -> Vec<ReferenceMeasurement> {
    let mut measurements = Vec::new();
    for pair in pair_observations {
        if pair.ch_a == reference_channel {
            measurements.push(ReferenceMeasurement {
                channel_index: pair.ch_b,
                tdoa_seconds: -pair.correlation.tdoa.lag_seconds,
                peak_value: pair.correlation.tdoa.peak_value,
                weight: pair.weight,
            });
        } else if pair.ch_b == reference_channel {
            measurements.push(ReferenceMeasurement {
                channel_index: pair.ch_a,
                tdoa_seconds: pair.correlation.tdoa.lag_seconds,
                peak_value: pair.correlation.tdoa.peak_value,
                weight: pair.weight,
            });
        }
    }
    measurements.sort_by_key(|measurement| measurement.channel_index);
    measurements
}

fn residual_rms(
    position_m: [f32; 3],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sound_speed_mps: f32,
) -> f32 {
    if measurements.is_empty() {
        return f32::INFINITY;
    }
    let mut mean_square = WeightedMeanSquare::default();
    for measurement in measurements {
        let predicted_tdoa_s = predicted_reference_tau_s(
            position_m,
            mic_positions_m[measurement.channel_index],
            mic_positions_m[reference_channel],
            sound_speed_mps,
        );
        mean_square.add(predicted_tdoa_s - measurement.tdoa_seconds, measurement.weight);
    }
    mean_square.value().sqrt()
}

fn refine_reference_position(
    initial_position_m: [f32; 3],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sound_speed_mps: f32,
) -> [f32; 3] {
    let mut position_m = initial_position_m;
    let mut best_residual_rms_seconds = residual_rms(
        position_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
    );
    let mut damping_lambda = 1.0e-4_f32;

    for _ in 0..24 {
        let reciprocal_sound_speed = 1.0 / sound_speed_mps.max(1.0);
        let reference_position_m = mic_positions_m[reference_channel];
        let reference_offset_m = sub(position_m, reference_position_m);
        let reference_distance_m = magnitude(reference_offset_m) + EPSILON;
        let reference_jacobian_scale = reciprocal_sound_speed / reference_distance_m;
        let mut jacobian_rows = Vec::with_capacity(measurements.len());
        let mut residuals = Vec::with_capacity(measurements.len());
        let mut row_weights = Vec::with_capacity(measurements.len());
        for measurement in measurements {
            let sensor_position_m = mic_positions_m[measurement.channel_index];
            let sensor_offset_m = sub(position_m, sensor_position_m);
            let sensor_distance_m = magnitude(sensor_offset_m) + EPSILON;
            let sensor_jacobian_scale = reciprocal_sound_speed / sensor_distance_m;
            let predicted_tdoa_s =
                (sensor_distance_m - reference_distance_m) * reciprocal_sound_speed;
            residuals.push(predicted_tdoa_s - measurement.tdoa_seconds);
            row_weights.push(measurement.weight);
            jacobian_rows.push([
                (sensor_offset_m[0] * sensor_jacobian_scale)
                    - (reference_offset_m[0] * reference_jacobian_scale),
                (sensor_offset_m[1] * sensor_jacobian_scale)
                    - (reference_offset_m[1] * reference_jacobian_scale),
                (sensor_offset_m[2] * sensor_jacobian_scale)
                    - (reference_offset_m[2] * reference_jacobian_scale),
            ]);
        }

        let mut normal_matrix = [[0.0_f32; 3]; 3];
        let mut normal_rhs = [0.0_f32; 3];
        // Weighted normal equations J^T W J, J^T W r; the weight multiplies
        // last so a 1.0 weight leaves every product bit-identical.
        for ((row, residual), weight) in jacobian_rows.iter().zip(&residuals).zip(&row_weights) {
            for out_axis in 0..3 {
                normal_rhs[out_axis] -= row[out_axis] * *residual * *weight;
                for in_axis in 0..3 {
                    normal_matrix[out_axis][in_axis] += row[out_axis] * row[in_axis] * *weight;
                }
            }
        }
        for axis in 0..3 {
            normal_matrix[axis][axis] += damping_lambda;
        }
        let Some(delta_m) = solve_3x3(normal_matrix, normal_rhs) else {
            break;
        };

        let mut candidate_delta_m = delta_m;
        let mut accepted = false;
        for _ in 0..8 {
            let candidate_position_m = add(position_m, candidate_delta_m);
            let candidate_residual_rms_seconds = residual_rms(
                candidate_position_m,
                reference_channel,
                measurements,
                mic_positions_m,
                sound_speed_mps,
            );
            if candidate_residual_rms_seconds < best_residual_rms_seconds {
                position_m = candidate_position_m;
                best_residual_rms_seconds = candidate_residual_rms_seconds;
                damping_lambda = (damping_lambda * 0.5).max(1.0e-6);
                accepted = true;
                break;
            }
            candidate_delta_m = scale(candidate_delta_m, 0.5);
        }

        if !accepted {
            damping_lambda = (damping_lambda * 4.0).min(1.0e3);
            if magnitude(delta_m) <= 1.0e-4 {
                break;
            }
            continue;
        }

        if magnitude(candidate_delta_m) <= 1.0e-4 {
            break;
        }
    }
    position_m
}

fn near_field_candidate(
    active_channels: &[usize],
    pair_observations: &[PairObservation],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
    allow_boundary_escape: bool,
) -> Option<LocalizationCandidate> {
    let grid = grid_from_bounds(
        active_channels,
        mic_positions_m,
        config.search_padding_m,
        config.grid_resolution_m,
        config.max_grid_points,
        config.half_space,
    );
    if grid.is_empty() {
        return None;
    }

    let mut scores = vec![0.0_f32; grid.len()];
    for pair in pair_observations {
        for (point_index, point_m) in grid.iter().enumerate() {
            let predicted_tau_s = predicted_pair_tau_s(
                *point_m,
                mic_positions_m[pair.ch_a],
                mic_positions_m[pair.ch_b],
                sound_speed_mps,
            );
            scores[point_index] +=
                pair.weight * sample_pair_correlation(&pair.correlation, predicted_tau_s);
        }
    }

    let (best_index, best_score) = scores
        .iter()
        .copied()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.partial_cmp(right).unwrap_or(Ordering::Equal))?;
    let centroid_m = centroid(active_channels, mic_positions_m);
    let mut ranked_grid_points: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked_grid_points
        .sort_by(|(_, left), (_, right)| right.partial_cmp(left).unwrap_or(Ordering::Equal));
    const REFINED_SRP_SEED_COUNT: usize = 8;
    ranked_grid_points.truncate(REFINED_SRP_SEED_COUNT.min(ranked_grid_points.len()));

    let mut best_position_m = grid[best_index];
    let mut refined_position_m = best_position_m;
    let mut residual_rms_seconds = f32::INFINITY;
    for (candidate_index, _) in ranked_grid_points {
        let candidate_seed_m = grid[candidate_index];
        let candidate_position_m = refine_reference_position(
            candidate_seed_m,
            reference_channel,
            measurements,
            mic_positions_m,
            sound_speed_mps,
        );
        let candidate_residual_rms_seconds = residual_rms(
            candidate_position_m,
            reference_channel,
            measurements,
            mic_positions_m,
            sound_speed_mps,
        );
        if candidate_residual_rms_seconds < residual_rms_seconds {
            best_position_m = candidate_seed_m;
            refined_position_m = candidate_position_m;
            residual_rms_seconds = candidate_residual_rms_seconds;
        }
    }
    let minimum_std_m = (config.grid_resolution_m * 0.5).max(0.05);
    let timing_resolution_seconds =
        1.0 / (sample_rate_hz.max(1) as f32 * config.interp_factor.max(1) as f32);
    let (mins, maxs) = padded_bounds(active_channels, mic_positions_m, config.search_padding_m);
    let boundary_clamped =
        is_boundary_clamped(best_position_m, mins, maxs, config.grid_resolution_m)
            && !is_well_inside_bounds(refined_position_m, mins, maxs, config.grid_resolution_m);
    let boundary_radius_m =
        magnitude(sub(best_position_m, centroid_m)).max(config.grid_resolution_m.max(0.05));

    if boundary_clamped && allow_boundary_escape {
        const BOUNDARY_ESCAPE_SEED_SCALES: [f32; 4] = [2.0, 4.0, 8.0, 16.0];
        const MIN_BOUNDARY_ESCAPE_RATIO_FOR_NEAR_UPGRADE: f32 = 4.0;
        let steering_direction = normalize_or_zero(sub(best_position_m, centroid_m));
        if magnitude(steering_direction) > EPSILON {
            for scale_factor in BOUNDARY_ESCAPE_SEED_SCALES {
                let seed_position_m = add(
                    centroid_m,
                    scale(steering_direction, boundary_radius_m * scale_factor),
                );
                let candidate_position_m = refine_reference_position(
                    seed_position_m,
                    reference_channel,
                    measurements,
                    mic_positions_m,
                    sound_speed_mps,
                );
                let candidate_residual_rms_seconds = residual_rms(
                    candidate_position_m,
                    reference_channel,
                    measurements,
                    mic_positions_m,
                    sound_speed_mps,
                );
                let candidate_boundary_escape_ratio =
                    magnitude(sub(candidate_position_m, centroid_m)) / boundary_radius_m;
                if candidate_boundary_escape_ratio >= MIN_BOUNDARY_ESCAPE_RATIO_FOR_NEAR_UPGRADE
                    && candidate_residual_rms_seconds < residual_rms_seconds
                {
                    refined_position_m = candidate_position_m;
                    residual_rms_seconds = candidate_residual_rms_seconds;
                }
            }
        }
    }

    let (position_covariance_m2, range_observability) = position_covariance_and_observability(
        refined_position_m,
        centroid_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        minimum_std_m,
    );
    Some(LocalizationCandidate {
        position_m: refined_position_m,
        steering_direction: normalize_or_zero(sub(refined_position_m, centroid_m)),
        position_covariance_m2,
        range_observability: Some(if boundary_clamped {
            range_observability.min(0.25)
        } else {
            range_observability
        }),
        range_projection_mode: Some(if boundary_clamped {
            RANGE_BOUNDARY
        } else {
            RANGE_REFINED
        }),
        bearing_cone_covariance: false,
        is_boundary_clamped: boundary_clamped,
        timing_resolution_seconds,
        residual_rms_seconds,
        contrast_score: ((best_score - median(&scores)) / (best_score.abs() + EPSILON))
            .clamp(0.0, 1.0),
    })
}

/// `single_array`: every active channel is on one array, whose far-field
/// bearing stays RANGE_ASYMPTOTIC (`range_projection::far_field_bearing_mode`).
#[allow(clippy::too_many_arguments)]
fn far_field_candidate(
    active_channels: &[usize],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
    single_array: bool,
) -> Option<LocalizationCandidate> {
    let (direction, direction_fit_residual) = pairwise_far_field_direction(
        active_channels,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
    )?;
    let range_estimate = fit_far_field_range(
        direction,
        centroid(active_channels, mic_positions_m),
        reference_channel,
        measurements,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        config,
    );
    let aperture_m = aperture(active_channels, mic_positions_m);
    let lateral_std_m = (config.grid_resolution_m * 0.5)
        .max(range_estimate.radius_m * direction_fit_residual.clamp(0.05, 0.6))
        .max(aperture_m * 0.5)
        .max(sound_speed_mps / sample_rate_hz.max(1) as f32);
    let radial_std_m = range_estimate.radial_std_m.max(lateral_std_m);
    // Replace the hard aperture gate (aperture <= 0.35 → RANGE_ASYMPTOTIC) with a
    // bearing-quality check. When the range axis is unobservable but the direction
    // fit is tight (residual < 0.5), give it the bearing cone covariance and,
    // for a multi-array solve, RANGE_BEARING_PROJECTED (one array stays
    // RANGE_ASYMPTOTIC, i.e. bearing_only). Cone radial (range) std = loosest of 4× solved range, the
    // amplitude-prior radial std (std_factor × prior_range, when supplied), and a
    // 200 m floor. Mirrors cartesian_tdoa.py's cone construction (Phase 1c).
    // Without an amplitude prior the projection distance stands in, as in
    // Python (`far_field_prior_radial_std_m` falls back to the initial range).
    let prior_radial_std_m = config
        .range_prior_std_m
        .unwrap_or(config.range_prior_m.unwrap_or(config.far_field_default_range_m));
    let bearing_cone_covariance =
        range_estimate.range_projection_mode == RANGE_ASYMPTOTIC && direction_fit_residual < 0.5;
    let (range_projection_mode, cone_radial_std_m) = if bearing_cone_covariance {
        // One array's far-field bearing stays asymptotic (bearing_only).
        let r = bearing_cone_radial_std_m(f64::from(range_estimate.radius_m), f64::from(prior_radial_std_m));
        (far_field_bearing_mode(single_array), r as f32)
    } else if range_estimate.range_projection_mode == RANGE_ASYMPTOTIC {
        (RANGE_ASYMPTOTIC, radial_std_m)
    } else {
        (range_estimate.range_projection_mode, radial_std_m)
    };
    let timing_resolution_seconds =
        1.0 / (sample_rate_hz.max(1) as f32 * config.interp_factor.max(1) as f32);
    Some(LocalizationCandidate {
        position_m: range_estimate.position_m,
        steering_direction: direction,
        position_covariance_m2: directional_covariance(direction, lateral_std_m, cone_radial_std_m),
        range_observability: Some(range_estimate.range_observability),
        range_projection_mode: Some(range_projection_mode),
        bearing_cone_covariance,
        is_boundary_clamped: false,
        timing_resolution_seconds,
        residual_rms_seconds: range_estimate.residual_rms_seconds,
        contrast_score: (1.0 - direction_fit_residual).clamp(0.0, 1.0),
    })
}

/// Candidate ranges are measured from the array centroid: the site frame's
/// origin can sit hundreds of metres from the sensors, which made the 20 m /
/// 100 m range tests below always (or never) pass for such a site.
fn select_candidate(
    near_field_candidate: Option<LocalizationCandidate>,
    far_field_candidate: Option<LocalizationCandidate>,
    array_centroid_m: [f32; 3],
) -> Option<LocalizationCandidate> {
    let range_from_array_m = |position_m: [f32; 3]| magnitude(sub(position_m, array_centroid_m));
    match (near_field_candidate, far_field_candidate) {
        (Some(near), Some(far)) => {
            let minimum_residual_improvement_seconds = near
                .timing_resolution_seconds
                .max(far.timing_resolution_seconds);
            let far_improves_enough = if matches!(
                far.range_projection_mode,
                Some(RANGE_ASYMPTOTIC) | Some(RANGE_BEARING_PROJECTED)
            ) && near.residual_rms_seconds.is_finite()
            {
                let near_range_m = range_from_array_m(near.position_m);
                far.residual_rms_seconds <= near.residual_rms_seconds * 0.12
                    || (near.is_boundary_clamped
                        && near_range_m > 20.0
                        && range_from_array_m(far.position_m) > 100.0
                        && far.residual_rms_seconds < near.residual_rms_seconds)
                    // When the near-field range is unobservable, the residual gap
                    // between near and far narrows because phase-slope-refined TDOAs
                    // let both models fit the near-planar wavefront well. A genuine
                    // near-field source still leaves the near fit clearly better
                    // (far/near ratio ≈ 0.85), while a truly distant source lets the
                    // far model fit appreciably better (ratio ≈ 0.5). Require far to
                    // fit at least ~1.7× better (≤ 0.6) — relaxed from the old 0.25
                    // which the cleaner TDOAs no longer reach — so distant sources
                    // surface as a high-contrast far-field bearing_projected estimate
                    // (known direction, honest range uncertainty) instead of an
                    // overconfident near-field range guess.
                    || (near.range_observability.unwrap_or(1.0) < 0.15
                        && far.contrast_score >= near.contrast_score + 0.2
                        && range_from_array_m(far.position_m) > 100.0
                        && far.residual_rms_seconds <= near.residual_rms_seconds * 0.6)
            } else {
                far.residual_rms_seconds + minimum_residual_improvement_seconds
                    < near.residual_rms_seconds
            };
            if far.residual_rms_seconds.is_finite()
                && (!near.residual_rms_seconds.is_finite() || far_improves_enough)
            {
                Some(far)
            } else {
                Some(near)
            }
        }
        (Some(near), None) => Some(near),
        (None, Some(far)) => Some(far),
        (None, None) => None,
    }
}

fn pairwise_far_field_direction(
    active_channels: &[usize],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sound_speed_mps: f32,
) -> Option<([f32; 3], f32)> {
    let mut relative_tdoa_seconds = vec![None; mic_positions_m.len()];
    relative_tdoa_seconds[reference_channel] = Some(0.0);
    for measurement in measurements {
        relative_tdoa_seconds[measurement.channel_index] = Some(measurement.tdoa_seconds);
    }

    let mut rows = Vec::new();
    let mut targets = Vec::new();
    // A channel whose pair with the reference was not admitted has no
    // relative TDOA; it is left out of the direction fit rather than voiding it.
    for (left_index, &channel_a) in active_channels.iter().enumerate() {
        let Some(tau_a_seconds) = relative_tdoa_seconds[channel_a] else {
            continue;
        };
        for &channel_b in &active_channels[left_index + 1..] {
            let Some(tau_b_seconds) = relative_tdoa_seconds[channel_b] else {
                continue;
            };
            rows.push(sub(mic_positions_m[channel_b], mic_positions_m[channel_a]));
            targets.push(sound_speed_mps * (tau_a_seconds - tau_b_seconds));
        }
    }
    let direction = solve_normal_equations(&rows, &targets)?;
    let direction = normalize_or_zero(direction);
    if magnitude(direction) <= EPSILON {
        return None;
    }
    let target_norm = targets
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt()
        .max(EPSILON);
    let fit_error = rows
        .iter()
        .zip(targets.iter())
        .map(|(row, target)| {
            let error = dot(*row, direction) - *target;
            error * error
        })
        .sum::<f32>()
        .sqrt()
        / target_norm;
    Some((direction, fit_error))
}

fn fit_far_field_range(
    direction: [f32; 3],
    centroid_m: [f32; 3],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
) -> FarFieldRangeEstimate {
    let max_range_m = config
        .far_field_max_range_m
        .max(config.far_field_default_range_m)
        .max(1.0);
    // Amplitude/SNR range prior (Phase 1c) overrides the fixed default projection
    // distance when supplied; otherwise the config default is used. Clamped into the
    // valid search band exactly like the fixed default.
    let prior_range_m = config
        .range_prior_m
        .unwrap_or(config.far_field_default_range_m);
    let default_range_m = prior_range_m.max(0.5).min(max_range_m);
    let mut left_m = 0.05_f32;
    let mut right_m = max_range_m;
    let inverse_phi = 0.618_033_95_f32;
    let mut c_m = right_m - ((right_m - left_m) * inverse_phi);
    let mut d_m = left_m + ((right_m - left_m) * inverse_phi);
    let mut fc = ray_mean_squared_error(
        c_m,
        direction,
        centroid_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
    );
    let mut fd = ray_mean_squared_error(
        d_m,
        direction,
        centroid_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
    );
    for _ in 0..48 {
        if (right_m - left_m) <= FAR_FIELD_RANGE_CONVERGENCE_TOLERANCE_M {
            break;
        }
        if fc < fd {
            right_m = d_m;
            d_m = c_m;
            fd = fc;
            c_m = right_m - ((right_m - left_m) * inverse_phi);
            fc = ray_mean_squared_error(
                c_m,
                direction,
                centroid_m,
                reference_channel,
                measurements,
                mic_positions_m,
                sound_speed_mps,
            );
        } else {
            left_m = c_m;
            c_m = d_m;
            fc = fd;
            d_m = left_m + ((right_m - left_m) * inverse_phi);
            fd = ray_mean_squared_error(
                d_m,
                direction,
                centroid_m,
                reference_channel,
                measurements,
                mic_positions_m,
                sound_speed_mps,
            );
        }
    }
    let radius_m = if fc.is_finite() || fd.is_finite() {
        if fc <= fd {
            c_m
        } else {
            d_m
        }
    } else {
        default_range_m
    };
    let residual_rms_seconds = ray_mean_squared_error(
        radius_m,
        direction,
        centroid_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
    )
    .sqrt();

    let delta_m = (radius_m * 0.05).abs().max(0.5).min(max_range_m * 0.25);
    let left_radius_m = (radius_m - delta_m).max(0.05);
    let right_radius_m = (radius_m + delta_m).min(max_range_m);
    let step_m = (right_radius_m - left_radius_m).max(EPSILON);
    let mut derivative_info = 0.0_f32;
    for measurement in measurements {
        let left_tau_s = predicted_reference_tau_s(
            add(centroid_m, scale(direction, left_radius_m)),
            mic_positions_m[measurement.channel_index],
            mic_positions_m[reference_channel],
            sound_speed_mps,
        );
        let right_tau_s = predicted_reference_tau_s(
            add(centroid_m, scale(direction, right_radius_m)),
            mic_positions_m[measurement.channel_index],
            mic_positions_m[reference_channel],
            sound_speed_mps,
        );
        let derivative = (right_tau_s - left_tau_s) / step_m;
        derivative_info += derivative * derivative;
    }
    let time_std_seconds = residual_rms_seconds.max(1.0 / sample_rate_hz.max(1) as f32);
    let radial_std_m = if derivative_info > EPSILON {
        time_std_seconds / derivative_info.sqrt()
    } else {
        max_range_m * 0.5
    };
    let range_scale_m = radius_m.abs().max(1.0);
    let aperture_m = aperture(
        &(0..mic_positions_m.len()).collect::<Vec<_>>(),
        mic_positions_m,
    );
    let geometric_range_observability = aperture_m / radius_m.abs().max(aperture_m).max(1.0);
    let range_observability = (range_scale_m / (range_scale_m + radial_std_m))
        .min(geometric_range_observability)
        .clamp(0.0, 1.0);
    let prior_radius_tolerance_m = (default_range_m * 0.02).max(0.5);
    let range_projection_mode = if (radius_m - default_range_m).abs() <= prior_radius_tolerance_m
        || range_observability < 0.10
        || radial_std_m >= radius_m.abs().max(1.0)
    {
        RANGE_ASYMPTOTIC
    } else {
        RANGE_REFINED
    };

    FarFieldRangeEstimate {
        position_m: add(centroid_m, scale(direction, radius_m)),
        radius_m,
        radial_std_m,
        range_observability,
        residual_rms_seconds,
        range_projection_mode,
    }
}

fn ray_mean_squared_error(
    radius_m: f32,
    direction: [f32; 3],
    centroid_m: [f32; 3],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sound_speed_mps: f32,
) -> f32 {
    if measurements.is_empty() {
        return f32::INFINITY;
    }
    let position_m = add(centroid_m, scale(direction, radius_m.max(0.05)));
    // Weighted like the near-field residual, so `select_candidate` compares
    // the two models on one scale.
    let mut mean_square = WeightedMeanSquare::default();
    for measurement in measurements {
        let predicted_tdoa_s = predicted_reference_tau_s(
            position_m,
            mic_positions_m[measurement.channel_index],
            mic_positions_m[reference_channel],
            sound_speed_mps,
        );
        mean_square.add(predicted_tdoa_s - measurement.tdoa_seconds, measurement.weight);
    }
    mean_square.value()
}

fn padded_bounds(
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    search_padding_m: f32,
) -> ([f32; 3], [f32; 3]) {
    let padding_m = search_padding_m.max(0.05);
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for &channel_index in active_channels {
        let position_m = mic_positions_m[channel_index];
        for axis in 0..3 {
            mins[axis] = mins[axis].min(position_m[axis] - padding_m);
            maxs[axis] = maxs[axis].max(position_m[axis] + padding_m);
        }
    }
    (mins, maxs)
}

fn is_boundary_clamped(
    position_m: [f32; 3],
    mins: [f32; 3],
    maxs: [f32; 3],
    grid_resolution_m: f32,
) -> bool {
    let margin_m = grid_resolution_m.max(0.05);
    (0..3).any(|axis| {
        (position_m[axis] - mins[axis]).abs() <= margin_m
            || (maxs[axis] - position_m[axis]).abs() <= margin_m
    })
}

fn is_well_inside_bounds(
    position_m: [f32; 3],
    mins: [f32; 3],
    maxs: [f32; 3],
    grid_resolution_m: f32,
) -> bool {
    let margin_m = grid_resolution_m.max(0.05);
    (0..3).all(|axis| {
        position_m[axis] > (mins[axis] + margin_m) && position_m[axis] < (maxs[axis] - margin_m)
    })
}

fn aperture(active_channels: &[usize], mic_positions_m: &[[f32; 3]]) -> f32 {
    let mut max_distance_m = 0.0_f32;
    for (left_index, &channel_a) in active_channels.iter().enumerate() {
        for &channel_b in &active_channels[left_index + 1..] {
            max_distance_m = max_distance_m.max(euclidean_distance(
                mic_positions_m[channel_a],
                mic_positions_m[channel_b],
            ));
        }
    }
    max_distance_m
}

fn diagonal_covariance(x_std_m: f32, y_std_m: f32, z_std_m: f32) -> [[f32; 3]; 3] {
    [
        [x_std_m * x_std_m, 0.0, 0.0],
        [0.0, y_std_m * y_std_m, 0.0],
        [0.0, 0.0, z_std_m * z_std_m],
    ]
}

fn directional_covariance(
    direction: [f32; 3],
    lateral_std_m: f32,
    radial_std_m: f32,
) -> [[f32; 3]; 3] {
    let radial_axis = normalize_or_zero(direction);
    if magnitude(radial_axis) <= EPSILON {
        return diagonal_covariance(lateral_std_m, lateral_std_m, lateral_std_m);
    }
    let mut helper_axis = [1.0_f32, 0.0, 0.0];
    if dot(radial_axis, helper_axis).abs() > 0.9 {
        helper_axis = [0.0, 1.0, 0.0];
    }
    let lateral_axis_a = normalize_or_zero(cross(radial_axis, helper_axis));
    let lateral_axis_b = normalize_or_zero(cross(radial_axis, lateral_axis_a));
    let radial_variance_m2 = radial_std_m.max(lateral_std_m).powi(2);
    let lateral_variance_m2 = lateral_std_m.powi(2);
    let mut covariance = [[0.0_f32; 3]; 3];
    accumulate_outer_product(&mut covariance, radial_axis, radial_variance_m2);
    accumulate_outer_product(&mut covariance, lateral_axis_a, lateral_variance_m2);
    accumulate_outer_product(&mut covariance, lateral_axis_b, lateral_variance_m2);
    covariance
}

fn accumulate_outer_product(covariance_m2: &mut [[f32; 3]; 3], axis: [f32; 3], variance_m2: f32) {
    for row in 0..3 {
        for col in 0..3 {
            covariance_m2[row][col] += axis[row] * axis[col] * variance_m2;
        }
    }
}

fn solve_normal_equations(rows: &[[f32; 3]], targets: &[f32]) -> Option<[f32; 3]> {
    if rows.is_empty() || rows.len() != targets.len() {
        return None;
    }
    let mut ata = [[0.0_f32; 3]; 3];
    let mut atb = [0.0_f32; 3];
    for (row, target) in rows.iter().zip(targets.iter()) {
        for out_axis in 0..3 {
            atb[out_axis] += row[out_axis] * *target;
            for in_axis in 0..3 {
                ata[out_axis][in_axis] += row[out_axis] * row[in_axis];
            }
        }
    }
    solve_3x3(ata, atb)
}

/// Pivot tolerance in f32 roundoff units of the matrix's largest absolute
/// entry. Elimination leaves a few ulps of that scale on an exactly singular
/// system, so a smaller tolerance accepts roundoff-singular Gram matrices and
/// returns ~1e12 solutions. Scale-relative because near-field normal matrices
/// have entries of 1e-5 to 1e-10 (squared 1/c Jacobians), where the old
/// absolute 1e-9 rejected well-conditioned systems.
const PIVOT_TOLERANCE_F32_EPSILONS: f32 = 16.0;

/// Infinity-norm condition number of the f32 matrix as given (computed in
/// f64 from its adjugate, so the estimate itself carries no f32 roundoff).
/// A pivot test alone misses some roundoff-singular Gram matrices (their
/// last pivot lands a few dozen ulps up); past `1 / (16 * f32::EPSILON)`
/// (~5e5) an f32 solve has no reliable digits, so the system is treated as
/// singular.
fn infinity_norm_condition_number(matrix: &[[f32; 3]; 3]) -> f64 {
    let m: [[f64; 3]; 3] = matrix.map(|row| row.map(f64::from));
    let cofactor = |r0: usize, r1: usize, c0: usize, c1: usize| {
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    // adjugate[i][j] = cofactor of m[j][i].
    let adjugate = [
        [cofactor(1, 2, 1, 2), -cofactor(0, 2, 1, 2), cofactor(0, 1, 1, 2)],
        [-cofactor(1, 2, 0, 2), cofactor(0, 2, 0, 2), -cofactor(0, 1, 0, 2)],
        [cofactor(1, 2, 0, 1), -cofactor(0, 2, 0, 1), cofactor(0, 1, 0, 1)],
    ];
    let determinant = m[0][0] * adjugate[0][0] + m[0][1] * adjugate[1][0] + m[0][2] * adjugate[2][0];
    let row_sum_norm = |rows: &[[f64; 3]; 3]| {
        rows.iter()
            .map(|row| row.iter().map(|entry| entry.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max)
    };
    if determinant == 0.0 || !determinant.is_finite() {
        return f64::INFINITY;
    }
    row_sum_norm(&m) * row_sum_norm(&adjugate) / determinant.abs()
}

fn solve_3x3(mut matrix: [[f32; 3]; 3], mut rhs: [f32; 3]) -> Option<[f32; 3]> {
    let matrix_scale = matrix
        .iter()
        .flatten()
        .fold(0.0_f32, |largest, entry| largest.max(entry.abs()));
    if !(matrix_scale.is_finite() && matrix_scale > 0.0) {
        return None;
    }
    let pivot_tolerance = PIVOT_TOLERANCE_F32_EPSILONS * f32::EPSILON * matrix_scale;
    let max_condition_number = 1.0 / f64::from(PIVOT_TOLERANCE_F32_EPSILONS * f32::EPSILON);
    if infinity_norm_condition_number(&matrix) > max_condition_number {
        return None;
    }
    for pivot in 0..3 {
        let mut best_row = pivot;
        let mut best_value = matrix[pivot][pivot].abs();
        for row in (pivot + 1)..3 {
            let candidate = matrix[row][pivot].abs();
            if candidate > best_value {
                best_value = candidate;
                best_row = row;
            }
        }
        if best_value <= pivot_tolerance {
            return None;
        }
        if best_row != pivot {
            matrix.swap(pivot, best_row);
            rhs.swap(pivot, best_row);
        }
        let pivot_value = matrix[pivot][pivot];
        for col in pivot..3 {
            matrix[pivot][col] /= pivot_value;
        }
        rhs[pivot] /= pivot_value;
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            // Exact zero only: skipping a small but real factor would leave
            // the elimination incomplete (non-symmetric inverses).
            if factor == 0.0 {
                continue;
            }
            for col in pivot..3 {
                matrix[row][col] -= factor * matrix[pivot][col];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    Some(rhs)
}

fn invert_3x3(matrix: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let col0 = solve_3x3(matrix, [1.0, 0.0, 0.0])?;
    let col1 = solve_3x3(matrix, [0.0, 1.0, 0.0])?;
    let col2 = solve_3x3(matrix, [0.0, 0.0, 1.0])?;
    Some([
        [col0[0], col1[0], col2[0]],
        [col0[1], col1[1], col2[1]],
        [col0[2], col1[2], col2[2]],
    ])
}

fn position_covariance_and_observability(
    position_m: [f32; 3],
    centroid_m: [f32; 3],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    minimum_std_m: f32,
) -> ([[f32; 3]; 3], f32) {
    let reciprocal_sound_speed = 1.0 / sound_speed_mps.max(1.0);
    let reference_position_m = mic_positions_m[reference_channel];
    let reference_offset_m = sub(position_m, reference_position_m);
    let reference_distance_m = magnitude(reference_offset_m) + EPSILON;
    let reference_jacobian_scale = reciprocal_sound_speed / reference_distance_m;
    let mut normal_matrix = [[0.0_f32; 3]; 3];
    for measurement in measurements {
        let sensor_position_m = mic_positions_m[measurement.channel_index];
        let sensor_offset_m = sub(position_m, sensor_position_m);
        let sensor_distance_m = magnitude(sensor_offset_m) + EPSILON;
        let sensor_jacobian_scale = reciprocal_sound_speed / sensor_distance_m;
        let jacobian_row = [
            (sensor_offset_m[0] * sensor_jacobian_scale)
                - (reference_offset_m[0] * reference_jacobian_scale),
            (sensor_offset_m[1] * sensor_jacobian_scale)
                - (reference_offset_m[1] * reference_jacobian_scale),
            (sensor_offset_m[2] * sensor_jacobian_scale)
                - (reference_offset_m[2] * reference_jacobian_scale),
        ];
        for out_axis in 0..3 {
            for in_axis in 0..3 {
                normal_matrix[out_axis][in_axis] +=
                    jacobian_row[out_axis] * jacobian_row[in_axis] * measurement.weight;
            }
        }
    }
    for axis in 0..3 {
        normal_matrix[axis][axis] += 1.0e-9;
    }
    let time_std_seconds = residual_rms(
        position_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
    )
    .max(1.0 / sample_rate_hz.max(1) as f32);
    let variance_floor_m2 = minimum_std_m * minimum_std_m;
    let mut covariance_m2 = invert_3x3(normal_matrix)
        .map(|inverse| scale_matrix(inverse, time_std_seconds * time_std_seconds))
        .unwrap_or_else(|| diagonal_covariance(minimum_std_m, minimum_std_m, minimum_std_m));
    for axis in 0..3 {
        covariance_m2[axis][axis] = covariance_m2[axis][axis].max(variance_floor_m2);
    }
    let direction = normalize_or_zero(sub(position_m, centroid_m));
    let radial_variance_m2 = quadratic_form(covariance_m2, direction).max(EPSILON);
    let trace = covariance_m2[0][0] + covariance_m2[1][1] + covariance_m2[2][2];
    let lateral_variance_m2 = ((trace - radial_variance_m2) * 0.5).max(EPSILON);
    let range_observability = (lateral_variance_m2
        / radial_variance_m2.max(lateral_variance_m2).max(EPSILON))
    .sqrt()
    .clamp(0.0, 1.0);
    (covariance_m2, range_observability)
}

fn scale_matrix(matrix: [[f32; 3]; 3], scalar: f32) -> [[f32; 3]; 3] {
    let mut out = [[0.0_f32; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = matrix[row][col] * scalar;
        }
    }
    out
}

fn quadratic_form(matrix: [[f32; 3]; 3], vector: [f32; 3]) -> f32 {
    let product = [
        (matrix[0][0] * vector[0]) + (matrix[0][1] * vector[1]) + (matrix[0][2] * vector[2]),
        (matrix[1][0] * vector[0]) + (matrix[1][1] * vector[1]) + (matrix[1][2] * vector[2]),
        (matrix[2][0] * vector[0]) + (matrix[2][1] * vector[1]) + (matrix[2][2] * vector[2]),
    ];
    dot(vector, product)
}

fn grid_from_bounds(
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    search_padding_m: f32,
    grid_resolution_m: f32,
    max_grid_points: usize,
    half_space: HalfSpace,
) -> Vec<[f32; 3]> {
    let padding_m = search_padding_m.max(0.05);
    let resolution_m = grid_resolution_m.max(0.05);

    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    let mut plane_z_sum = 0.0_f32;
    for &channel_index in active_channels {
        let position_m = mic_positions_m[channel_index];
        for axis in 0..3 {
            mins[axis] = mins[axis].min(position_m[axis] - padding_m);
            maxs[axis] = maxs[axis].max(position_m[axis] + padding_m);
        }
        plane_z_sum += position_m[2];
    }

    // D7: a coplanar array's TDOA solution is mirror-symmetric across its own
    // plane. Clamping the z-search bound to the array's own mean-z plane
    // halves the grid to the physically-constrained side instead of wasting
    // points (and solver ambiguity) on the unreachable side.
    if !active_channels.is_empty() {
        let plane_z_m = plane_z_sum / active_channels.len() as f32;
        match half_space {
            HalfSpace::Upper => mins[2] = mins[2].max(plane_z_m),
            HalfSpace::Lower => maxs[2] = maxs[2].min(plane_z_m),
            HalfSpace::None => {}
        }
    }

    let xs = axis_points(mins[0], maxs[0], resolution_m);
    let ys = axis_points(mins[1], maxs[1], resolution_m);
    let zs = axis_points(mins[2], maxs[2], resolution_m);
    let total_points = xs.len() * ys.len() * zs.len();
    if total_points == 0 {
        return Vec::new();
    }

    let step = ((total_points as f32 / max_grid_points.max(1) as f32).ceil() as usize).max(1);
    // Visit only the kept points (x-major, z fastest, as before): a km-spread
    // cluster's box holds ~10^8 points, so walking every one cost seconds.
    let (y_count, z_count) = (ys.len(), zs.len());
    (0..total_points)
        .step_by(step)
        .map(|point_index| {
            let z_index = point_index % z_count;
            let y_index = (point_index / z_count) % y_count;
            let x_index = point_index / (z_count * y_count);
            [xs[x_index], ys[y_index], zs[z_index]]
        })
        .collect()
}

fn axis_points(min_m: f32, max_m: f32, resolution_m: f32) -> Vec<f32> {
    let mut values = Vec::new();
    let mut current_m = min_m;
    while current_m <= max_m + (resolution_m * 0.5) {
        values.push(current_m);
        current_m += resolution_m;
    }
    values
}

fn sample_pair_correlation(correlation: &GccPhatCorrelation, tau_seconds: f32) -> f32 {
    if correlation.lags_seconds.len() < 2 || correlation.magnitudes.is_empty() {
        return 0.0;
    }
    let step_seconds = correlation.lags_seconds[1] - correlation.lags_seconds[0];
    if step_seconds <= 0.0 {
        return 0.0;
    }
    let position = (tau_seconds - correlation.lags_seconds[0]) / step_seconds;
    if !(0.0..=(correlation.magnitudes.len().saturating_sub(1) as f32)).contains(&position) {
        return 0.0;
    }
    let lower_index = position.floor() as usize;
    let upper_index = position.ceil() as usize;
    if lower_index == upper_index {
        return correlation.magnitudes[lower_index];
    }
    let fraction = position - lower_index as f32;
    let lower_value = correlation.magnitudes[lower_index];
    let upper_value = correlation.magnitudes[upper_index];
    lower_value + ((upper_value - lower_value) * fraction)
}

fn predicted_pair_tau_s(
    position_m: [f32; 3],
    position_a_m: [f32; 3],
    position_b_m: [f32; 3],
    sound_speed_mps: f32,
) -> f32 {
    let distance_a_m = euclidean_distance(position_m, position_a_m) + EPSILON;
    let distance_b_m = euclidean_distance(position_m, position_b_m) + EPSILON;
    (distance_a_m - distance_b_m) / sound_speed_mps.max(1.0)
}

fn predicted_reference_tau_s(
    position_m: [f32; 3],
    sensor_position_m: [f32; 3],
    reference_position_m: [f32; 3],
    sound_speed_mps: f32,
) -> f32 {
    let reference_distance_m = euclidean_distance(position_m, reference_position_m) + EPSILON;
    let sensor_distance_m = euclidean_distance(position_m, sensor_position_m) + EPSILON;
    (sensor_distance_m - reference_distance_m) / sound_speed_mps.max(1.0)
}

fn centroid(active_channels: &[usize], mic_positions_m: &[[f32; 3]]) -> [f32; 3] {
    let mut mean = [0.0_f32; 3];
    if active_channels.is_empty() {
        return mean;
    }
    for &channel_index in active_channels {
        let position_m = mic_positions_m[channel_index];
        for axis in 0..3 {
            mean[axis] += position_m[axis];
        }
    }
    for item in &mut mean {
        *item /= active_channels.len() as f32;
    }
    mean
}

fn median(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = ordered.len() / 2;
    if ordered.len().is_multiple_of(2) {
        (ordered[middle - 1] + ordered[middle]) * 0.5
    } else {
        ordered[middle]
    }
}

fn window_rms(window: &[f32]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    let energy = window.iter().map(|sample| sample * sample).sum::<f32>();
    (energy / window.len() as f32).sqrt()
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(v: [f32; 3], scalar: f32) -> [f32; 3] {
    [v[0] * scalar, v[1] * scalar, v[2] * scalar]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        (a[1] * b[2]) - (a[2] * b[1]),
        (a[2] * b[0]) - (a[0] * b[2]),
        (a[0] * b[1]) - (a[1] * b[0]),
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn magnitude(v: [f32; 3]) -> f32 {
    dot(v, v).sqrt()
}

fn normalize_or_zero(v: [f32; 3]) -> [f32; 3] {
    let norm = magnitude(v);
    if norm <= EPSILON {
        [0.0, 0.0, 0.0]
    } else {
        [v[0] / norm, v[1] / norm, v[2] / norm]
    }
}

fn euclidean_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    magnitude(sub(a, b))
}

#[cfg(test)]
#[path = "srp_phat_reference_floor_tests.rs"]
mod srp_phat_reference_floor_tests;

#[cfg(test)]
#[path = "srp_phat_energy_floor_dilution_tests.rs"]
mod srp_phat_energy_floor_dilution_tests;

#[cfg(test)]
#[path = "srp_phat_linear_solve_tests.rs"]
mod srp_phat_linear_solve_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tetrahedral_solver_recovers_near_field_position_on_sirith_fixture() {
        let mics = [
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ];
        let source_position_m = [0.20, 0.10, 0.15];
        let channels = synthesize_point_source_channels(source_position_m, &mics, 16_000, 1_024);
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            16_000,
            343.2,
            SrpPhatConfig {
                grid_resolution_m: 0.05,
                search_padding_m: 0.3,
                ..SrpPhatConfig::default()
            },
        );
        assert_eq!(evaluation.pair_tdoas.len(), 6);
        assert_eq!(evaluation.localization.resolved_algorithm, "srp_phat");
        let recovered_position_m = evaluation.localization.position_m.expect("SRP position");
        assert!(
            euclidean_distance(recovered_position_m, source_position_m) <= 0.08,
            "expected <= 0.08 m error, got recovered={:?} source={:?} mode={:?}",
            recovered_position_m,
            source_position_m,
            evaluation.localization.range_projection_mode,
        );
        assert!(evaluation.localization.position_covariance_m2.is_some());
        assert!(evaluation.localization.range_observability.is_some());

        let expected_direction =
            normalize_or_zero(sub(source_position_m, centroid(&[0, 1, 2, 3], &mics)));
        assert!(
            dot(
                evaluation.localization.steering_direction,
                expected_direction
            ) > 0.95
        );
        assert!(
            evaluation.localization.confidence >= 0.20,
            "expected confidence >= 0.20, got {} mode={:?}",
            evaluation.localization.confidence,
            evaluation.localization.range_projection_mode,
        );
    }

    const FAR_FIELD_ESCAPE_FIXTURE_BAND_HZ: [f32; 2] = [50.0, 3430.0];

    #[test]
    fn tetrahedral_solver_far_field_candidate_escapes_near_field_grid_bounds() {
        let mics = [
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ];
        let source_position_m = [80.0, 34.0, 11.0];
        let channels = synthesize_point_source_channels(source_position_m, &mics, 48_000, 8_192);
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            48_000,
            343.2,
            SrpPhatConfig {
                grid_resolution_m: 0.05,
                search_padding_m: 0.3,
                far_field_default_range_m: 60.0,
                far_field_max_range_m: 250.0,
                // Pinned: at ~90 m the white-noise near/far choice flips with
                // the band edge alone (probed 2026-11-25: other source
                // positions flip at 3000, 3200 and 3400 Hz), so this fixture
                // keeps the band it was written at instead of the tetra's
                // derived 3266 Hz ceiling.
                band_policy: LocalizationBandPolicy::with_intra_array_band(FAR_FIELD_ESCAPE_FIXTURE_BAND_HZ),
                ..SrpPhatConfig::default()
            },
        );
        let config = SrpPhatConfig {
            grid_resolution_m: 0.05,
            search_padding_m: 0.3,
            far_field_default_range_m: 60.0,
            far_field_max_range_m: 250.0,
            band_policy: LocalizationBandPolicy::with_intra_array_band(FAR_FIELD_ESCAPE_FIXTURE_BAND_HZ),
            ..SrpPhatConfig::default()
        };
        let pair_observations = build_pair_observations(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            48_000,
            343.2,
            config.band_policy,
            config.interp_factor,
        );
        let reference_channel = [0, 1, 2, 3]
            .into_iter()
            .max_by(|left, right| {
                window_rms(&channels[*left])
                    .partial_cmp(&window_rms(&channels[*right]))
                    .unwrap_or(Ordering::Equal)
            })
            .expect("reference channel");
        let measured_tdoa = build_reference_measurements(reference_channel, &pair_observations);
        let near_candidate = near_field_candidate(
            &[0, 1, 2, 3],
            &pair_observations,
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            false,
        );
        let far_candidate = far_field_candidate(
            &[0, 1, 2, 3],
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            true,
        );
        let recovered_position_m = evaluation
            .localization
            .position_m
            .expect("far-field position");
        let array_centroid_m = centroid(&[0, 1, 2, 3], &mics);
        let recovered_offset_m = sub(recovered_position_m, array_centroid_m);
        let expected_direction = normalize_or_zero(sub(source_position_m, array_centroid_m));
        assert!(
            magnitude(recovered_offset_m) > 20.0,
            "expected far-field escape, got recovered={:?} near={:?} far={:?}",
            recovered_position_m,
            near_candidate,
            far_candidate,
        );
        assert!(dot(normalize_or_zero(recovered_offset_m), expected_direction) > 0.8);
        assert!(evaluation.localization.position_covariance_m2.is_some());
        assert!(evaluation.localization.range_observability.is_some());
        // One array: the far-field bearing stays range_asymptotic (bearing_only).
        assert_eq!(
            evaluation.localization.range_projection_mode.as_deref(),
            Some("range_asymptotic")
        );
    }

    #[test]
    fn tetrahedral_solver_matches_python_near_field_regression_at_mid_range() {
        let mics = [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.0, 0.05],
        ];
        let source_position_m = [1.5, 0.6, 0.4];
        let channel_count = 8_640_usize;
        let channels =
            synthesize_point_source_channels(source_position_m, &mics, 48_000, channel_count);
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            48_000,
            343.2,
            SrpPhatConfig {
                grid_resolution_m: 0.05,
                search_padding_m: 0.3,
                far_field_default_range_m: 60.0,
                far_field_max_range_m: 250.0,
                // Pinned, like the geometry above: this fixture reproduces a
                // Python capture taken at 300-3500 Hz.  It sits right on the
                // near/far-field decision boundary and flips to the far-field
                // candidate under small band changes, so it measures parity
                // with that capture, not the quality of the shipped default.
                band_policy: LocalizationBandPolicy::with_intra_array_band([300.0, 3500.0]),
                ..SrpPhatConfig::default()
            },
        );
        let config = SrpPhatConfig {
            grid_resolution_m: 0.05,
            search_padding_m: 0.3,
            far_field_default_range_m: 60.0,
            far_field_max_range_m: 250.0,
            band_policy: LocalizationBandPolicy::with_intra_array_band([300.0, 3500.0]),
            ..SrpPhatConfig::default()
        };
        let pair_observations = build_pair_observations(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            48_000,
            343.2,
            config.band_policy,
            config.interp_factor,
        );
        let reference_channel = [0, 1, 2, 3]
            .into_iter()
            .max_by(|left, right| {
                window_rms(&channels[*left])
                    .partial_cmp(&window_rms(&channels[*right]))
                    .unwrap_or(Ordering::Equal)
            })
            .expect("reference channel");
        let measured_tdoa = build_reference_measurements(reference_channel, &pair_observations);
        let near_candidate = near_field_candidate(
            &[0, 1, 2, 3],
            &pair_observations,
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            false,
        );
        let far_candidate = far_field_candidate(
            &[0, 1, 2, 3],
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            true,
        );

        let recovered_position_m = evaluation
            .localization
            .position_m
            .expect("mid-range position");
        let array_centroid_m = centroid(&[0, 1, 2, 3], &mics);
        let expected_direction = normalize_or_zero(sub(source_position_m, array_centroid_m));
        let recovered_direction = normalize_or_zero(sub(recovered_position_m, array_centroid_m));

        assert!(dot(recovered_direction, expected_direction) > 0.95);
        assert!(
            euclidean_distance(recovered_position_m, source_position_m) <= 1.5,
            "expected <= 1.5 m error, got recovered={:?} near={:?} far={:?}",
            recovered_position_m,
            near_candidate,
            far_candidate,
        );
        assert_ne!(
            evaluation.localization.range_projection_mode.as_deref(),
            Some("range_asymptotic")
        );
    }

    #[test]
    fn tetrahedral_solver_far_edge_source_reports_bearing_only() {
        let mics = [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.0, 0.05],
        ];
        let source_position_m = [4.0, -2.0, 1.0];
        let channel_count = 8_640_usize;
        let channels =
            synthesize_point_source_channels(source_position_m, &mics, 48_000, channel_count);
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            48_000,
            343.2,
            SrpPhatConfig {
                grid_resolution_m: 0.05,
                search_padding_m: 0.3,
                far_field_default_range_m: 60.0,
                far_field_max_range_m: 250.0,
                ..SrpPhatConfig::default()
            },
        );

        let config = SrpPhatConfig {
            grid_resolution_m: 0.05,
            search_padding_m: 0.3,
            far_field_default_range_m: 60.0,
            far_field_max_range_m: 250.0,
            ..SrpPhatConfig::default()
        };
        let pair_observations = build_pair_observations(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            48_000,
            343.2,
            config.band_policy,
            config.interp_factor,
        );
        let reference_channel = [0, 1, 2, 3]
            .into_iter()
            .max_by(|left, right| {
                window_rms(&channels[*left])
                    .partial_cmp(&window_rms(&channels[*right]))
                    .unwrap_or(Ordering::Equal)
            })
            .expect("reference channel");
        let measured_tdoa = build_reference_measurements(reference_channel, &pair_observations);
        let near_candidate = near_field_candidate(
            &[0, 1, 2, 3],
            &pair_observations,
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            false,
        );
        let far_candidate = far_field_candidate(
            &[0, 1, 2, 3],
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            true,
        );

        let recovered_position_m = evaluation
            .localization
            .position_m
            .expect("far-edge position");
        let array_centroid_m = centroid(&[0, 1, 2, 3], &mics);
        let expected_direction = normalize_or_zero(sub(source_position_m, array_centroid_m));
        let recovered_direction = normalize_or_zero(sub(recovered_position_m, array_centroid_m));

        // The bearing must stay accurate even though the range is unobservable.
        assert!(dot(recovered_direction, expected_direction) > 0.95);
        // At ~4.6 m a 5 cm array cannot resolve range — wavefront curvature across
        // the aperture is sub-sample. One array's honest result is a bearing with
        // the range declared unobservable (range_asymptotic, bearing_only; owner
        // decision 2026-12-11), never a falsely precise near-field range.
        assert_eq!(
            evaluation.localization.range_projection_mode.as_deref(),
            Some("range_asymptotic"),
            "expected range_asymptotic, got mode={:?} recovered={:?} near={:?} far={:?}",
            evaluation.localization.range_projection_mode,
            recovered_position_m,
            near_candidate,
            far_candidate,
        );
        assert!(
            evaluation.localization.range_observability.unwrap_or(1.0) < 0.15,
            "expected low range observability, got {:?}",
            evaluation.localization.range_observability,
        );
        // The bearing cone keeps its tiny range observability from scaling the
        // bearing's confidence (no ×clamp(0.35, 1.0) multiplier), so a tight
        // bearing rides the 2D tier's 0.20 cap rather than falling below it.
        assert!(
            (evaluation.localization.confidence - 0.20).abs() < 1e-6,
            "single-array bearing confidence should sit at the 0.20 cap, got {}",
            evaluation.localization.confidence,
        );
        // The same channels as a multi-array solve still promote, with the same cone.
        let single_array_far = far_candidate.expect("far-field candidate");
        assert!(single_array_far.bearing_cone_covariance);
        let network_far = far_field_candidate(
            &[0, 1, 2, 3],
            reference_channel,
            &measured_tdoa,
            &mics,
            48_000,
            343.2,
            config,
            false,
        )
        .expect("far-field candidate");
        assert_eq!(network_far.range_projection_mode, Some(RANGE_BEARING_PROJECTED));
        assert_eq!(network_far.position_covariance_m2, single_array_far.position_covariance_m2);
    }

    #[test]
    fn confidence_caps_per_mode_match_contract() {
        // Perfect fit/peak/contrast → base_confidence = 1.0. The per-mode caps then
        // decide the final ceiling.
        let base = LocalizationCandidate {
            position_m: [60.0, 0.0, 0.0],
            steering_direction: [1.0, 0.0, 0.0],
            position_covariance_m2: [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]],
            range_observability: Some(0.9),
            range_projection_mode: Some("range_refined"),
            bearing_cone_covariance: false,
            is_boundary_clamped: false,
            timing_resolution_seconds: 1.0e-5,
            residual_rms_seconds: 0.0,
            contrast_score: 1.0,
        };
        let tau_scale = 1.0e-4;
        let peak_score = 1.0;

        // Asymptotic: range AND bearing uncertain → harsh 0.20 cap.
        let asymptotic = LocalizationCandidate {
            range_projection_mode: Some("range_asymptotic"),
            ..base
        };
        let (conf, obs) =
            candidate_confidence_and_observability(&asymptotic, peak_score, tau_scale);
        assert!(
            conf <= 0.20 + 1e-6,
            "asymptotic confidence must be capped at 0.20, got {conf}"
        );
        assert!(
            obs.unwrap() <= 0.05 + 1e-6,
            "asymptotic obs cap 0.05, got {obs:?}"
        );

        // Bearing-projected with a tiny range_observability: the ×clamp(0.35,1.0)
        // multiplier is skipped, so confidence rides the 0.85 cap, NOT ~0.35.
        let bearing = LocalizationCandidate {
            range_projection_mode: Some("range_bearing_projected"),
            bearing_cone_covariance: true,
            range_observability: Some(0.05),
            ..base
        };
        let (conf, obs) = candidate_confidence_and_observability(&bearing, peak_score, tau_scale);
        assert!(
            (conf - 0.85).abs() < 1e-6,
            "bearing-projected confidence should hit the 0.85 cap, got {conf}"
        );
        assert!(
            obs.unwrap() <= 0.05 + 1e-6,
            "bearing obs cap 0.05, got {obs:?}"
        );

        // Refined: no cap; low observability still attenuates via the multiplier.
        let refined = LocalizationCandidate {
            range_observability: Some(0.5),
            ..base
        };
        let (conf, _obs) = candidate_confidence_and_observability(&refined, peak_score, tau_scale);
        assert!(
            (conf - 0.5).abs() < 1e-6,
            "refined confidence should attenuate by observability (0.5), got {conf}"
        );
    }

    #[test]
    fn tight_array_boundary_clamp_requires_stronger_prior_projected_improvement() {
        let near_boundary = LocalizationCandidate {
            position_m: [0.0, 0.0, 0.0],
            steering_direction: [1.0, 0.0, 0.0],
            position_covariance_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            range_observability: Some(0.25),
            range_projection_mode: Some("range_boundary"),
            bearing_cone_covariance: false,
            is_boundary_clamped: true,
            timing_resolution_seconds: 1.0e-5,
            residual_rms_seconds: 1.0,
            contrast_score: 0.8,
        };
        let near_interior = LocalizationCandidate {
            is_boundary_clamped: false,
            range_projection_mode: Some("range_refined"),
            ..near_boundary
        };
        let marginal_far = LocalizationCandidate {
            position_m: [50.0, 0.0, 0.0],
            steering_direction: [1.0, 0.0, 0.0],
            position_covariance_m2: [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            range_observability: Some(0.05),
            range_projection_mode: Some("range_asymptotic"),
            bearing_cone_covariance: false,
            is_boundary_clamped: false,
            timing_resolution_seconds: 1.0e-5,
            residual_rms_seconds: 0.4,
            contrast_score: 0.6,
        };

        let selected_boundary = select_candidate(Some(near_boundary), Some(marginal_far), [0.0; 3])
            .expect("boundary-clamped near candidate");
        assert_eq!(
            selected_boundary.range_projection_mode,
            Some("range_boundary")
        );

        let selected_interior = select_candidate(Some(near_interior), Some(marginal_far), [0.0; 3])
            .expect("interior near candidate");
        assert_eq!(
            selected_interior.range_projection_mode,
            Some("range_refined")
        );
    }

    #[test]
    fn sirith_fixture_pair_tdoas_match_python_oracle_signs_and_order() {
        let mics = [
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ];
        let source_position_m = [0.20, 0.10, 0.15];
        let channels = synthesize_point_source_channels(source_position_m, &mics, 16_000, 1_024);
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            16_000,
            343.2,
            SrpPhatConfig {
                grid_resolution_m: 0.05,
                search_padding_m: 0.3,
                ..SrpPhatConfig::default()
            },
        );

        let strongest_channel = [0, 1, 2, 3]
            .into_iter()
            .max_by(|left, right| {
                window_rms(&channels[*left])
                    .partial_cmp(&window_rms(&channels[*right]))
                    .unwrap_or(Ordering::Equal)
            })
            .expect("fixture should have a reference channel");
        assert_eq!(strongest_channel, 3);

        let expected_pair_delay_samples = [
            ((0, 1), 1.5_f32),
            ((0, 2), -0.5_f32),
            ((0, 3), 1.5_f32),
            ((1, 2), -2.0_f32),
            ((1, 3), 0.25_f32),
            ((2, 3), 2.0_f32),
        ];

        for ((ch_a, ch_b), expected_delay_samples) in expected_pair_delay_samples {
            let pair = evaluation
                .pair_tdoas
                .iter()
                .find(|pair| pair.ch_a == ch_a && pair.ch_b == ch_b)
                .expect("expected pair TDOA for oracle comparison");
            assert!(
                (pair.tdoa.delay_samples - expected_delay_samples).abs() < 0.6,
                "expected pair ({}, {}) near Python oracle {} samples, got {}",
                ch_a,
                ch_b,
                expected_delay_samples,
                pair.tdoa.delay_samples
            );
            assert_eq!(
                pair.tdoa.delay_samples.is_sign_positive(),
                expected_delay_samples.is_sign_positive(),
                "expected pair ({}, {}) to preserve Python oracle sign",
                ch_a,
                ch_b
            );
        }
    }

    #[test]
    fn degraded_partial_array_stays_explicit() {
        let mics = [
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ];
        let source_position_m = [0.20, 0.10, 0.15];
        let channels = synthesize_point_source_channels(source_position_m, &mics, 16_000, 1_024);
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2],
            &mics,
            16_000,
            343.2,
            SrpPhatConfig::default(),
        );

        assert_eq!(
            evaluation.localization.resolved_algorithm,
            "srp_phat_degraded_partial_array"
        );
        assert_eq!(evaluation.localization.confidence, 0.0);
        assert!(evaluation.localization.position_m.is_none());
        assert_eq!(evaluation.pair_tdoas.len(), 3);
    }

    #[test]
    fn low_energy_windows_degrade_cleanly() {
        let mics = [
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ];
        let channels = [
            vec![0.0; 512],
            vec![0.0; 512],
            vec![0.0; 512],
            vec![0.0; 512],
        ];
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            16_000,
            343.2,
            SrpPhatConfig::default(),
        );

        assert_eq!(
            evaluation.localization.resolved_algorithm,
            "srp_phat_degraded_low_energy"
        );
        assert!(evaluation.localization.position_m.is_none());
        assert_eq!(evaluation.localization.confidence, 0.0);
    }

    #[test]
    fn uncorrelated_windows_return_low_confidence() {
        let mics = [
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ];
        let channels = [
            pseudo_random_with_seed(0x1111_1111, 1_024),
            pseudo_random_with_seed(0x2222_2222, 1_024),
            pseudo_random_with_seed(0x3333_3333, 1_024),
            pseudo_random_with_seed(0x4444_4444, 1_024),
        ];
        let evaluation = estimate_tetrahedral_steering(
            &channels,
            &[0, 1, 2, 3],
            &mics,
            16_000,
            343.2,
            SrpPhatConfig {
                grid_resolution_m: 0.05,
                search_padding_m: 0.3,
                ..SrpPhatConfig::default()
            },
        );
        assert_eq!(evaluation.localization.resolved_algorithm, "srp_phat");
        assert!(evaluation.localization.confidence < 0.2);
    }

    #[test]
    fn sample_pair_correlation_interpolates_between_adjacent_bins() {
        let correlation = GccPhatCorrelation {
            lags_seconds: vec![-0.001, 0.0, 0.001],
            magnitudes: vec![0.2, 1.0, 0.4],
            tdoa: crate::gcc_phat::TdoaResult {
                delay_samples: 0.0,
                lag_seconds: 0.0,
                confidence: 1.0,
                peak_value: 1.0,
                negative_to_positive_peak_ratio: None,
            },
        };

        assert_eq!(sample_pair_correlation(&correlation, -0.001), 0.2);
        assert_eq!(sample_pair_correlation(&correlation, 0.0), 1.0);
        assert!((sample_pair_correlation(&correlation, -0.0005) - 0.6).abs() < 1.0e-6);
        assert!((sample_pair_correlation(&correlation, 0.0005) - 0.7).abs() < 1.0e-6);
        assert_eq!(sample_pair_correlation(&correlation, -0.002), 0.0);
        assert_eq!(sample_pair_correlation(&correlation, 0.002), 0.0);
    }

    #[test]
    fn far_field_range_fit_converges_with_acoustic_tolerance() {
        let mics = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ];
        let active_channels = [0, 1, 2, 3];
        let centroid_m = centroid(&active_channels, &mics);
        let direction = normalize_or_zero([0.84, 0.42, 0.34]);
        let expected_radius_m = 80.0;
        let source_position_m = add(centroid_m, scale(direction, expected_radius_m));
        let reference_channel = 0;
        let measurements: Vec<ReferenceMeasurement> = [1, 2, 3]
            .into_iter()
            .map(|channel_index| ReferenceMeasurement {
                channel_index,
                tdoa_seconds: predicted_reference_tau_s(
                    source_position_m,
                    mics[channel_index],
                    mics[reference_channel],
                    343.2,
                ),
                peak_value: 1.0,
                weight: 1.0,
            })
            .collect();

        let range_estimate = fit_far_field_range(
            direction,
            centroid_m,
            reference_channel,
            &measurements,
            &mics,
            48_000,
            343.2,
            SrpPhatConfig {
                far_field_default_range_m: 60.0,
                far_field_max_range_m: 250.0,
                ..SrpPhatConfig::default()
            },
        );

        assert!(
            (range_estimate.radius_m - expected_radius_m).abs() <= 0.10,
            "expected radius near {expected_radius_m}, got {}",
            range_estimate.radius_m,
        );
        assert!(
            dot(
                normalize_or_zero(sub(range_estimate.position_m, centroid_m)),
                direction,
            ) > 0.999
        );
        assert!(range_estimate.residual_rms_seconds.is_finite());
    }

    #[test]
    fn far_field_range_fit_converges_at_one_km_within_iteration_bound() {
        // Phase 2 compute audit: at the 1 km envelope the golden-section search still
        // converges to the 0.05 m tolerance well within the hard 48-iteration cap.
        // Theoretical bound: iterations = ceil(ln(tol / range) / ln(phi)).
        let max_range_m: f64 = 1000.0;
        let tol_m: f64 = FAR_FIELD_RANGE_CONVERGENCE_TOLERANCE_M as f64;
        let inverse_phi: f64 = 0.618_033_988_75;
        let iterations = ((tol_m / max_range_m).ln() / inverse_phi.ln()).ceil() as i32;
        assert!(
            iterations <= 48,
            "golden-section needs {iterations} iters at 1 km, exceeds the 48 cap"
        );

        // And it actually resolves a 900 m source with a wide (10 m) array.
        let mics = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ];
        let active_channels = [0, 1, 2, 3];
        let centroid_m = centroid(&active_channels, &mics);
        let direction = normalize_or_zero([0.6, 0.5, 0.62]);
        let expected_radius_m = 900.0;
        let source_position_m = add(centroid_m, scale(direction, expected_radius_m));
        let reference_channel = 0;
        let measurements: Vec<ReferenceMeasurement> = [1, 2, 3]
            .into_iter()
            .map(|channel_index| ReferenceMeasurement {
                channel_index,
                tdoa_seconds: predicted_reference_tau_s(
                    source_position_m,
                    mics[channel_index],
                    mics[reference_channel],
                    343.2,
                ),
                peak_value: 1.0,
                weight: 1.0,
            })
            .collect();
        let range_estimate = fit_far_field_range(
            direction,
            centroid_m,
            reference_channel,
            &measurements,
            &mics,
            48_000,
            343.2,
            SrpPhatConfig {
                far_field_default_range_m: 50.0,
                far_field_max_range_m: 1000.0,
                ..SrpPhatConfig::default()
            },
        );
        // A 10 m array resolves range at 900 m to within a few percent.
        assert!(
            (range_estimate.radius_m - expected_radius_m).abs() <= 0.05 * expected_radius_m,
            "expected radius near {expected_radius_m}, got {}",
            range_estimate.radius_m,
        );
        assert!(range_estimate.residual_rms_seconds.is_finite());
    }

    #[test]
    fn fit_far_field_range_is_fast_at_one_km() {
        // Phase 6 compute budget: the 1 km golden-section fit must stay well under
        // 1 ms so it never threatens the localization cadence.
        let mics = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ];
        let active_channels = [0, 1, 2, 3];
        let centroid_m = centroid(&active_channels, &mics);
        let direction = normalize_or_zero([0.6, 0.5, 0.62]);
        let source_position_m = add(centroid_m, scale(direction, 900.0));
        let reference_channel = 0;
        let measurements: Vec<ReferenceMeasurement> = [1, 2, 3]
            .into_iter()
            .map(|channel_index| ReferenceMeasurement {
                channel_index,
                tdoa_seconds: predicted_reference_tau_s(
                    source_position_m,
                    mics[channel_index],
                    mics[reference_channel],
                    343.2,
                ),
                peak_value: 1.0,
                weight: 1.0,
            })
            .collect();
        let config = SrpPhatConfig {
            far_field_default_range_m: 50.0,
            far_field_max_range_m: 1000.0,
            ..SrpPhatConfig::default()
        };
        // Warm up, then time a batch to amortise timer overhead.
        let iterations = 200;
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            let _ = fit_far_field_range(
                direction,
                centroid_m,
                reference_channel,
                &measurements,
                &mics,
                48_000,
                343.2,
                config,
            );
        }
        let per_call = start.elapsed() / iterations;
        assert!(
            per_call < std::time::Duration::from_millis(1),
            "fit_far_field_range at 1 km took {per_call:?}/call (budget <1 ms)"
        );
    }

    fn synthesize_point_source_channels(
        source_position_m: [f32; 3],
        mic_positions_m: &[[f32; 3]; 4],
        sample_rate_hz: u32,
        output_len: usize,
    ) -> [Vec<f32>; 4] {
        let source = pseudo_random_with_seed(0x1234_5678, output_len + 64);
        let delays_samples = mic_positions_m.map(|position_m| {
            euclidean_distance(source_position_m, position_m) / 343.2 * sample_rate_hz as f32
        });
        let min_delay_samples = delays_samples.iter().copied().fold(f32::INFINITY, f32::min);
        delays_samples.map(|delay_samples| {
            fractional_delay(&source, delay_samples - min_delay_samples, output_len)
        })
    }

    fn fractional_delay(source: &[f32], delay_samples: f32, output_len: usize) -> Vec<f32> {
        (0..output_len)
            .map(|sample_index| {
                let source_index = sample_index as f32 - delay_samples;
                if source_index < 0.0 || source_index + 1.0 >= source.len() as f32 {
                    return 0.0;
                }
                let lower_index = source_index.floor() as usize;
                let upper_index = lower_index + 1;
                let fraction = source_index - lower_index as f32;
                (source[lower_index] * (1.0 - fraction)) + (source[upper_index] * fraction)
            })
            .collect()
    }

    fn pseudo_random_with_seed(mut seed: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 as f32) / (i32::MAX as f32)
            })
            .collect()
    }

    // --- Distance-matrix coverage (single tetra + synchronized multi-node) ----
    //
    // The N-sensor synthesizers below generalize `synthesize_point_source_channels`
    // (hard-typed to a 4-mic array) to any number of microphones, so the
    // geometry-agnostic solver can be exercised with combined positions from
    // several nodes. Like the Python `synthesize_multinode_windows` helper, a
    // single *global* minimum delay is subtracted so inter-node arrival timing
    // (the parallax that makes range observable) is preserved.

    const SIRITH_TETRA_OFFSETS_M: [[f32; 3]; 4] = [
        [-0.016238, 0.025000, -0.010205],
        [0.027063, 0.000000, -0.010205],
        [-0.016238, -0.025000, -0.010205],
        [0.005413, 0.000000, 0.030615],
    ];

    fn relative_delays_samples(
        source_position_m: [f32; 3],
        mic_positions_m: &[[f32; 3]],
        sample_rate_hz: u32,
    ) -> Vec<f32> {
        let delays: Vec<f32> = mic_positions_m
            .iter()
            .map(|position_m| {
                euclidean_distance(source_position_m, *position_m) / 343.2 * sample_rate_hz as f32
            })
            .collect();
        let min_delay = delays.iter().copied().fold(f32::INFINITY, f32::min);
        delays.into_iter().map(|delay| delay - min_delay).collect()
    }

    fn synthesize_point_source_channels_n(
        source_position_m: [f32; 3],
        mic_positions_m: &[[f32; 3]],
        sample_rate_hz: u32,
        output_len: usize,
    ) -> Vec<Vec<f32>> {
        let relative = relative_delays_samples(source_position_m, mic_positions_m, sample_rate_hz);
        let max_delay = relative.iter().copied().fold(0.0_f32, f32::max).ceil() as usize;
        let source = pseudo_random_with_seed(0x1234_5678, output_len + max_delay + 64);
        relative
            .iter()
            .map(|delay| fractional_delay(&source, *delay, output_len))
            .collect()
    }

    fn synthesize_tone_source_channels_n(
        source_position_m: [f32; 3],
        mic_positions_m: &[[f32; 3]],
        freq_hz: f32,
        sample_rate_hz: u32,
        output_len: usize,
    ) -> Vec<Vec<f32>> {
        let relative = relative_delays_samples(source_position_m, mic_positions_m, sample_rate_hz);
        relative
            .iter()
            .map(|delay| {
                (0..output_len)
                    .map(|sample_index| {
                        let t = (sample_index as f32 - delay) / sample_rate_hz as f32;
                        if t < 0.0 {
                            0.0
                        } else {
                            (2.0 * std::f32::consts::PI * freq_hz * t).sin()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Flat microphone list for a tetra node at `tetra_origin_m` plus single-mic
    /// "point" nodes at `point_origins_m`.
    fn multinode_mics(tetra_origin_m: [f32; 3], point_origins_m: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut mics: Vec<[f32; 3]> = SIRITH_TETRA_OFFSETS_M
            .iter()
            .map(|offset| {
                [
                    tetra_origin_m[0] + offset[0],
                    tetra_origin_m[1] + offset[1],
                    tetra_origin_m[2] + offset[2],
                ]
            })
            .collect();
        mics.extend_from_slice(point_origins_m);
        mics
    }

    fn array_centroid(mics: &[[f32; 3]]) -> [f32; 3] {
        let channels: Vec<usize> = (0..mics.len()).collect();
        centroid(&channels, mics)
    }

    fn bearing_dot(localization: &SrpPhatLocalization, expected_direction: [f32; 3]) -> f32 {
        dot(localization.steering_direction, expected_direction)
    }

    const SINGLE_TETRA_DISTANCES_M: [f32; 4] = [2.0, 10.0, 100.0, 1000.0];

    fn look_direction() -> [f32; 3] {
        normalize_or_zero([0.6, 0.7, 0.39])
    }

    // Single tetra: a bearing instrument at every range. Direction is recovered
    // accurately from 2 m to 1 km; range is not observable for a ~7 cm array
    // (mirrors `test_single_tetra_distance_matrix` on the Python side).
    #[test]
    fn distance_matrix_single_tetra_reports_accurate_bearing() {
        let mics: Vec<[f32; 3]> = SIRITH_TETRA_OFFSETS_M.to_vec();
        let centroid_m = array_centroid(&mics);
        let direction = look_direction();
        for distance_m in SINGLE_TETRA_DISTANCES_M {
            let source_position_m = [
                centroid_m[0] + direction[0] * distance_m,
                centroid_m[1] + direction[1] * distance_m,
                centroid_m[2] + direction[2] * distance_m,
            ];
            let channels =
                synthesize_point_source_channels_n(source_position_m, &mics, 16_000, 8_192);
            let evaluation = estimate_tetrahedral_steering(
                &channels,
                &[0, 1, 2, 3],
                &mics,
                16_000,
                343.2,
                SrpPhatConfig {
                    grid_resolution_m: 0.05,
                    search_padding_m: 0.3,
                    far_field_default_range_m: 60.0,
                    far_field_max_range_m: 250.0,
                    ..SrpPhatConfig::default()
                },
            );
            let observed = bearing_dot(&evaluation.localization, direction);
            assert!(
                observed > 0.9,
                "distance {distance_m} m: bearing dot {observed} too low (dir={:?})",
                evaluation.localization.steering_direction,
            );
        }
    }

    // Synchronized multi-node fusion. The geometry-agnostic SRP-PHAT solver
    // accepts the combined microphone positions of several nodes — here a 4-mic
    // tetra plus three single-mic "point" nodes (7 sensors) — and fuses them
    // into a single estimate.
    //
    // SCOPE: this solver is a *near-field grid* method. It fixes position for a
    // source that falls within (roughly) the array aperture and reports bearing
    // for anything well beyond it. Wide-baseline, long-range *position* fusion
    // (e.g. a 1 km source) is the job of the Python cartesian-TDOA engine and is
    // covered by tests/test_localization_distance_matrix.py. Here we verify (a)
    // multi-node fusion produces an accurate position for an in-range source for
    // both a tight and a wider cluster, and (b) a far source degrades gracefully
    // to a bearing-only estimate with honestly collapsed range observability.
    fn multinode_config() -> SrpPhatConfig {
        SrpPhatConfig {
            grid_resolution_m: 1.0,
            search_padding_m: 10.0,
            far_field_default_range_m: 250.0,
            far_field_max_range_m: 2_000.0,
            max_grid_points: 200_000,
            // Plain PHAT on cross-node pairs: this white-noise fixture's tight
            // layout at 10 m has a second SRP maximum 2.95 m off that wins
            // under any PHAT-beta below 1 (probed 0.9/0.8/0.7 on 2026-11-25;
            // the other seven multinode cases are unchanged), so it pins the
            // weighting it was written for. Beta exists for band-limited
            // sources in the wide cross-node band, which white noise is not.
            band_policy: LocalizationBandPolicy {
                cross_node_phat_beta: 1.0,
                ..LocalizationBandPolicy::default()
            },
            ..SrpPhatConfig::default()
        }
    }

    const MULTINODE_TIGHT_POINTS_M: [[f32; 3]; 3] =
        [[8.0, 0.0, 3.0], [0.0, 8.0, 1.0], [8.0, 8.0, 4.0]];
    const MULTINODE_WIDE_POINTS_M: [[f32; 3]; 3] =
        [[50.0, 0.0, 6.0], [0.0, 50.0, 1.0], [50.0, 50.0, 9.0]];

    fn localize_multinode(
        point_origins_m: &[[f32; 3]],
        distance_m: f32,
    ) -> (SrpPhatLocalization, [f32; 3], [f32; 3]) {
        let direction = look_direction();
        let mics = multinode_mics([0.0, 0.0, 1.5], point_origins_m);
        let active: Vec<usize> = (0..mics.len()).collect();
        let centroid_m = array_centroid(&mics);
        let source_position_m = [
            centroid_m[0] + direction[0] * distance_m,
            centroid_m[1] + direction[1] * distance_m,
            centroid_m[2] + direction[2] * distance_m,
        ];
        let channels = synthesize_point_source_channels_n(source_position_m, &mics, 16_000, 16_384);
        // The tetra is one array; each point mic is its own node.
        let array_index_by_channel: Vec<usize> = (0..mics.len())
            .map(|channel| channel.saturating_sub(SIRITH_TETRA_OFFSETS_M.len() - 1))
            .collect();
        let evaluation = estimate_tetrahedral_steering_with_solve_constraints(
            &channels,
            &active,
            &mics,
            16_000,
            343.2,
            multinode_config(),
            SolveChannelConstraints {
                array_index_by_channel: Some(&array_index_by_channel),
                ..SolveChannelConstraints::default()
            },
        );
        (evaluation.localization, source_position_m, direction)
    }

    #[test]
    fn out_of_range_active_channel_degrades_instead_of_panicking() {
        let mics = SIRITH_TETRA_OFFSETS_M.to_vec();
        let windows = vec![vec![0.1_f32; 1024]; mics.len()];
        let in_range = [0, 1, 2, 3];
        let beyond_windows = [0, 1, 2, 3, 4];
        let short_array_index = [0_usize; 3];
        let reason = "srp_phat_degraded_invalid_channel_layout";

        let too_few_mics = estimate_tetrahedral_steering(
            &windows,
            &beyond_windows,
            &mics,
            16_000,
            343.2,
            SrpPhatConfig::default(),
        );
        assert_eq!(too_few_mics.localization.resolved_algorithm, reason);
        assert!(too_few_mics.localization.position_m.is_none());

        let too_few_windows = estimate_tetrahedral_steering(
            &windows[..3],
            &in_range,
            &mics,
            16_000,
            343.2,
            SrpPhatConfig::default(),
        );
        assert_eq!(too_few_windows.localization.resolved_algorithm, reason);

        let short_array_index_result = estimate_tetrahedral_steering_with_solve_constraints(
            &windows,
            &in_range,
            &mics,
            16_000,
            343.2,
            SrpPhatConfig::default(),
            SolveChannelConstraints {
                array_index_by_channel: Some(&short_array_index),
                ..SolveChannelConstraints::default()
            },
        );
        assert_eq!(short_array_index_result.localization.resolved_algorithm, reason);
    }

    #[test]
    fn distance_matrix_multinode_near_field_position_fix() {
        // (points, distance_m, max_error_m, min_bearing_dot)
        let cases: [(&[[f32; 3]], f32, f32, f32); 3] = [
            (&MULTINODE_TIGHT_POINTS_M, 2.0, 1.0, 0.95),
            (&MULTINODE_TIGHT_POINTS_M, 10.0, 1.0, 0.95),
            (&MULTINODE_WIDE_POINTS_M, 10.0, 3.0, 0.95),
        ];
        for (points, distance_m, max_error_m, min_bearing_dot) in cases {
            let (localization, source_position_m, direction) =
                localize_multinode(points, distance_m);
            let position_m = localization
                .position_m
                .unwrap_or_else(|| panic!("{distance_m} m: expected a fused position"));
            let error_m = euclidean_distance(position_m, source_position_m);
            assert!(
                error_m <= max_error_m,
                "{distance_m} m: fused position error {error_m:.2} m exceeded {max_error_m:.2} m (pos={position_m:?})",
            );
            let observed_bearing = bearing_dot(&localization, direction);
            assert!(
                observed_bearing > min_bearing_dot,
                "{distance_m} m: bearing dot {observed_bearing} below {min_bearing_dot}",
            );
        }
    }

    #[test]
    fn distance_matrix_multinode_far_source_is_bearing_only() {
        // A 1 km source is far beyond the cluster aperture: the grid solver can
        // no longer fix range, but the steering direction stays accurate and the
        // reported range observability collapses.
        let (localization, _source_position_m, direction) =
            localize_multinode(&MULTINODE_TIGHT_POINTS_M, 1000.0);
        let observed_bearing = bearing_dot(&localization, direction);
        assert!(
            observed_bearing > 0.99,
            "far source bearing dot {observed_bearing} too low",
        );
        if let Some(observability) = localization.range_observability {
            assert!(
                observability < 0.10,
                "expected collapsed range observability for a far source, got {observability}",
            );
        }
    }

    // Frequency sensitivity, scoped to the tight tetra where a pure tone is
    // spatially unambiguous. The ~5 cm tetra baseline aliases above
    // c / (2 * d_max) ≈ 3.2 kHz, so the band is sampled below that limit.
    #[test]
    fn distance_matrix_single_tetra_tone_band_bearing() {
        let mics: Vec<[f32; 3]> = SIRITH_TETRA_OFFSETS_M.to_vec();
        let centroid_m = array_centroid(&mics);
        let direction = look_direction();
        for freq_hz in [500.0_f32, 1500.0, 2500.0] {
            for distance_m in [2.0_f32, 100.0] {
                let source_position_m = [
                    centroid_m[0] + direction[0] * distance_m,
                    centroid_m[1] + direction[1] * distance_m,
                    centroid_m[2] + direction[2] * distance_m,
                ];
                let channels = synthesize_tone_source_channels_n(
                    source_position_m,
                    &mics,
                    freq_hz,
                    16_000,
                    8_192,
                );
                let evaluation = estimate_tetrahedral_steering(
                    &channels,
                    &[0, 1, 2, 3],
                    &mics,
                    16_000,
                    343.2,
                    SrpPhatConfig {
                        grid_resolution_m: 0.05,
                        search_padding_m: 0.3,
                        far_field_default_range_m: 60.0,
                        far_field_max_range_m: 250.0,
                        ..SrpPhatConfig::default()
                    },
                );
                let observed = bearing_dot(&evaluation.localization, direction);
                assert!(
                    observed > 0.85,
                    "{freq_hz} Hz @ {distance_m} m: bearing dot {observed} too low",
                );
            }
        }
    }

    fn planar_mics() -> [[f32; 3]; 5] {
        let r = 0.025 * std::f32::consts::FRAC_1_SQRT_2;
        [
            [r, r, 0.0],
            [-r, r, 0.0],
            [-r, -r, 0.0],
            [r, -r, 0.0],
            [0.0, 0.0, 0.0],
        ]
    }

    #[test]
    fn half_space_none_produces_symmetric_grid_around_array_plane() {
        let mics = planar_mics();
        let grid = grid_from_bounds(&[0, 1, 2, 3, 4], &mics, 0.1, 0.05, 60_000, HalfSpace::None);
        assert!(grid.iter().any(|p| p[2] < 0.0));
        assert!(grid.iter().any(|p| p[2] > 0.0));
    }

    #[test]
    fn half_space_upper_clamps_grid_to_non_negative_z() {
        let mics = planar_mics();
        let grid = grid_from_bounds(&[0, 1, 2, 3, 4], &mics, 0.1, 0.05, 60_000, HalfSpace::Upper);
        assert!(!grid.is_empty());
        assert!(grid.iter().all(|p| p[2] >= -1e-6));
        assert!(grid.iter().any(|p| p[2] > 0.0));
    }

    #[test]
    fn half_space_lower_clamps_grid_to_non_positive_z() {
        let mics = planar_mics();
        let grid = grid_from_bounds(&[0, 1, 2, 3, 4], &mics, 0.1, 0.05, 60_000, HalfSpace::Lower);
        assert!(!grid.is_empty());
        assert!(grid.iter().all(|p| p[2] <= 1e-6));
        assert!(grid.iter().any(|p| p[2] < 0.0));
    }

    #[test]
    fn half_space_clamps_relative_to_pitched_array_plane_not_world_origin() {
        // A "pitched" node: the array plane itself sits off the world-frame
        // z=0 origin (e.g. mounted at a 2m height offset carried through in
        // mic_positions_m). The clamp must key off the array's own mean-z
        // plane, not an assumed world origin.
        let mut mics = planar_mics();
        for m in &mut mics {
            m[2] += 2.0;
        }
        let grid = grid_from_bounds(&[0, 1, 2, 3, 4], &mics, 0.1, 0.05, 60_000, HalfSpace::Upper);
        assert!(!grid.is_empty());
        assert!(grid.iter().all(|p| p[2] >= 2.0 - 1e-6));
        assert!(grid.iter().any(|p| p[2] > 2.0));
    }

    #[test]
    fn half_space_from_wire_str_matches_node_spec_values() {
        assert_eq!(HalfSpace::from_wire_str("upper"), HalfSpace::Upper);
        assert_eq!(HalfSpace::from_wire_str("lower"), HalfSpace::Lower);
        assert_eq!(HalfSpace::from_wire_str("none"), HalfSpace::None);
        assert_eq!(HalfSpace::from_wire_str("garbage"), HalfSpace::None);
    }
}

#[cfg(test)]
#[path = "srp_phat_pair_filter_tests.rs"]
mod srp_phat_pair_filter_tests;

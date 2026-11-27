//! Preliminary couple bearing (plan §Couples): two chirp-synced mono phones
//! hear one call, the host measures one TDOA τ = arrival(A) − arrival(B)
//! (positive: the source is toward B), and the live chirp range gives the
//! baseline d. That fixes a cone about the line A → B:
//!
//! - far field, cos θ = c·τ / d (θ = 0: end-fire beyond B, π/2 broadside,
//!   π: beyond A);
//! - near field, the exact locus is the hyperbola branch
//!   |x − A| − |x − B| = c·τ, whose asymptote is that θ.
//!
//! The cone is mirror-ambiguous about the line, and the line's heading is
//! unknown (GPS cannot give it at a few metres), so the result lives in the
//! couple's own frame. Walking-track heading, synthetic aperture and stereo
//! phones (which break the mirror) are deferred.
//!
//! The TDOA reuses onset detection and band-limited GCC-PHAT from
//! `onset_clustering` (one pick per onset frame, robustly combined); no new
//! estimator. A TDOA longer than the baseline beyond its σ is reported as a
//! failure, never clamped silently.

use crate::protocol::detection_messages::CoupleBearingRecord;
use crate::protocol::wire_codes::FrequencyBandHz;
use crate::protocol::NodeId;

use super::call_pipeline_types::{CallContext, CallLocalizationRequest, ClipSetLocalizer, LocalizedCallRecord};

pub use super::couple_tdoa_picks::{combine_pair_picks, CombinedPairTdoa, PairTdoaPick};

/// A couple is exactly two phones with clips for one call.
pub const COUPLE_NODE_COUNT: usize = 2;

#[derive(Debug, Clone, PartialEq)]
pub struct CoupleBearingConfig {
    pub enabled: bool,
    /// An onset frame's GCC-PHAT pick counts only with a normalised peak at
    /// least this (1 = perfectly coherent). Onset detection already gates
    /// on band SNR (`OnsetClusteringConfig::active_band_snr_db`), so this
    /// stays low: faint long-range calls must not be gated out.
    pub minimum_pair_peak_value: f64,
    pub minimum_contributing_onset_frames: usize,
    /// Onsets and GCC-PHAT run over the detection's Stage-1 band widened by
    /// this on each side. Measured (FFI couple test): the post-detection
    /// chirp round lands inside the clip window, its self-path onset spans
    /// every onset sub-band, and over the full band it read as end-fire
    /// toward the emitter (τ = ±d/c) instead of the bird.
    pub call_band_margin_hz: f64,
    /// The widened call band is cut to at most this width about its centre:
    /// a broadband trigger must not reopen the chirp round's onsets.
    pub maximum_call_band_width_hz: f64,
    /// A call band overlapping the onset band by less than this is refused
    /// (`CoupleCallBandError::OutsideOnsetBand`), never inverted.
    pub minimum_call_band_width_hz: f64,
    /// Fewest onset sub-bands over the call band (the full-band pipeline's
    /// sub-band width is kept, but a narrow call still gets a flux profile).
    pub minimum_call_subband_count: usize,
    /// Floor on the combined pick σ (a single frame has no spread estimate):
    /// a little under one 24 kHz clip sample, as `pair_timing_std_floor_s`.
    pub pick_sigma_floor_s: f64,
    /// Picks further than this many robust σ (or two floors) from the
    /// median are echoes or another source and are left out.
    pub pick_inlier_sigma_multiple: f64,
    /// Onset frames of one call share their path, so the inliers' standard
    /// error divides by at most this many effective frames, not √n.
    pub maximum_effective_independent_onset_frames: f64,
    /// Picks the inlier gate rejected widen σ (their weighted RMS distance)
    /// once they carry at least this share of the pick weight: the frames
    /// disagree and the inlier cluster may be the wrong one (end-fire
    /// multipath in rendered audio: 1–1.5 ms between clusters).
    pub disagreement_minimum_rejected_weight_fraction: f64,
    /// Cycle ambiguity: when the fine GCC-PHAT peak one carrier period from
    /// the pick reaches this fraction of it, σ grows linearly up to
    /// `cycle_ambiguity_sigma_carrier_periods` periods (adjacent peak equal
    /// to the pick). Measured: near-field rendered calls slipped one 5.4 kHz
    /// cycle (184 µs) with every frame agreeing; adjacent peaks were 0.95–0.99.
    pub cycle_ambiguity_minimum_peak_ratio: f64,
    pub cycle_ambiguity_sigma_carrier_periods: f64,
    /// Cone σ is the half-width of acos over cos θ ± this many cosine σ,
    /// divided by the multiple: equal to first order at broadside, and
    /// honest near end-fire where acos is steep on one side only.
    pub cone_sigma_interval_multiple: f64,
    /// End-fire clamp: |c·τ| may exceed d by this many σ (noise at the
    /// line's ends) and is clamped to the axis; beyond it the pair is
    /// inconsistent (wrong pick or stale baseline) and the bearing fails.
    pub end_fire_excess_tolerance_sigma: f64,
    /// Display: hyperbola branch sampled out to this many baselines from
    /// the couple's midpoint, at this many points per mirror ray.
    pub display_hyperbola_maximum_range_baselines: f64,
    pub display_hyperbola_point_count: usize,
}

impl Default for CoupleBearingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            minimum_pair_peak_value: 0.15,
            minimum_contributing_onset_frames: 1,
            call_band_margin_hz: 500.0,
            maximum_call_band_width_hz: 8_000.0,
            minimum_call_band_width_hz: 500.0,
            minimum_call_subband_count: 4,
            pick_sigma_floor_s: 25e-6,
            pick_inlier_sigma_multiple: 3.0,
            maximum_effective_independent_onset_frames: 2.0,
            disagreement_minimum_rejected_weight_fraction: 0.25,
            cycle_ambiguity_minimum_peak_ratio: 0.5,
            cycle_ambiguity_sigma_carrier_periods: 0.7,
            cone_sigma_interval_multiple: 2.0,
            end_fire_excess_tolerance_sigma: 3.0,
            display_hyperbola_maximum_range_baselines: 20.0,
            display_hyperbola_point_count: 16,
        }
    }
}

impl CoupleBearingConfig {
    /// Fewest clips worth fetching for a call: two when couple bearings are
    /// on (a bout with only two ready phones still gets a cone), otherwise
    /// what a full fix needs.
    pub fn minimum_clips_to_fetch(&self, minimum_clips_for_fix: usize) -> usize {
        if self.enabled {
            COUPLE_NODE_COUNT.min(minimum_clips_for_fix)
        } else {
            minimum_clips_for_fix
        }
    }
}

/// What a localizer measured for a two-clip call (pick σ only, no clocks).
#[derive(Debug, Clone, PartialEq)]
pub struct PairTdoaMeasurement {
    pub node_a: NodeId,
    pub node_b: NodeId,
    pub tdoa_s: f64,
    pub pick_sigma_s: f64,
    pub contributing_onset_frames: usize,
    /// The earliest onset frame the host detected in the clips, on the
    /// island reference clock (None: this localizer does not detect onsets).
    pub first_detected_onset_reference_s: Option<f64>,
}

/// Which end of the couple's line the source is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoupleEnd {
    NodeA,
    NodeB,
}

/// The cone about A → B a TDOA and baseline give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupleCone {
    /// c·τ, metres (positive: B heard first, the source is toward B).
    pub path_difference_m: f64,
    pub baseline_m: f64,
    pub cone_angle_rad: f64,
    pub cone_sigma_rad: f64,
    /// None when |τ| is within its σ of broadside (either end fits).
    pub nearer_end: Option<CoupleEnd>,
}

/// θ = acos(c·τ / d). σ maps cos θ ± k·σ_cos through acos and takes the
/// larger side over k: first order at broadside, and near end-fire it covers
/// the steep side (a first-order σ at a biased estimate there under-reports).
pub fn cone_from_tdoa(
    tdoa_s: f64,
    tdoa_sigma_s: f64,
    baseline_m: f64,
    baseline_sigma_m: f64,
    sound_speed_mps: f64,
    config: &CoupleBearingConfig,
) -> Result<CoupleCone, String> {
    if !(baseline_m > 0.0) || !tdoa_s.is_finite() {
        return Err(format!("unusable couple geometry: baseline {baseline_m} m, tdoa {tdoa_s} s"));
    }
    let path_difference_m = sound_speed_mps * tdoa_s;
    let cosine = path_difference_m / baseline_m;
    let cosine_sigma = ((sound_speed_mps * tdoa_sigma_s / baseline_m).powi(2) + (cosine * baseline_sigma_m / baseline_m).powi(2)).sqrt();
    let excess = cosine.abs() - 1.0;
    if excess > config.end_fire_excess_tolerance_sigma * cosine_sigma {
        return Err(format!("|c·τ| = {:.3} m exceeds the {baseline_m:.3} m baseline beyond its σ", path_difference_m.abs()));
    }
    let clamped = cosine.clamp(-1.0, 1.0);
    let cone_angle_rad = clamped.acos();
    let multiple = config.cone_sigma_interval_multiple.max(f64::EPSILON);
    let angle_at = |offset: f64| (clamped + offset * multiple * cosine_sigma).clamp(-1.0, 1.0).acos();
    let cone_sigma_rad = (angle_at(-1.0) - cone_angle_rad).abs().max((angle_at(1.0) - cone_angle_rad).abs()) / multiple;
    let nearer_end = if tdoa_s.abs() <= tdoa_sigma_s {
        None
    } else if tdoa_s > 0.0 {
        Some(CoupleEnd::NodeB)
    } else {
        Some(CoupleEnd::NodeA)
    };
    Ok(CoupleCone {
        path_difference_m,
        baseline_m,
        cone_angle_rad,
        cone_sigma_rad: cone_sigma_rad.min(std::f64::consts::PI),
        nearer_end,
    })
}

/// The near-field hyperbola point `range_m` from the couple's midpoint, in
/// the couple frame (x along A → B, y ≥ 0; mirror: −y). Foci at ±d/2,
/// semi-major |c·τ|/2; `None` inside the vertex or for |c·τ| ≥ d.
pub fn couple_frame_hyperbola_point(path_difference_m: f64, baseline_m: f64, range_m: f64) -> Option<[f64; 2]> {
    let focal = baseline_m / 2.0;
    let semi_major = path_difference_m.abs() / 2.0;
    if semi_major >= focal || range_m < semi_major {
        return None;
    }
    let semi_minor_squared = focal * focal - semi_major * semi_major;
    // x = s·a·cosh t, y = b·sinh t with x² + y² = R² gives cosh² t = (R² + b²) / c².
    let cosh_squared = (range_m * range_m + semi_minor_squared) / (focal * focal);
    let side = if path_difference_m > 0.0 { 1.0 } else { -1.0 };
    let x = side * semi_major * cosh_squared.sqrt();
    let y = (semi_minor_squared * (cosh_squared - 1.0)).max(0.0).sqrt();
    Some([x, y])
}

/// The two-clip result the host logs and binds to an entity.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupleBearingEstimate {
    pub node_a: NodeId,
    pub node_b: NodeId,
    pub tdoa_s: f64,
    pub tdoa_sigma_s: f64,
    pub baseline_m: f64,
    pub baseline_sigma_m: f64,
    pub cone: CoupleCone,
    pub contributing_onset_frames: usize,
    pub first_detected_onset_reference_s: Option<f64>,
}

impl CoupleBearingEstimate {
    pub fn nearer_node(&self) -> Option<NodeId> {
        self.cone.nearer_end.map(|end| match end {
            CoupleEnd::NodeA => self.node_a,
            CoupleEnd::NodeB => self.node_b,
        })
    }

    /// The logged record for `call`. Its time is the call onset when the call
    /// has one, else the clip window centre; the first-onset offset is read
    /// from the nominal clip start (onset − `clip_pre_onset_s`).
    pub fn wire_record(&self, call: &LocalizedCallRecord, clip_pre_onset_s: f64, bird_entity_id: Option<u64>) -> CoupleBearingRecord {
        let first_detected_onset_offset_s = call
            .call_onset_reference_s
            .zip(self.first_detected_onset_reference_s)
            .map(|(call_onset_s, first_onset_s)| first_onset_s - (call_onset_s - clip_pre_onset_s));
        CoupleBearingRecord {
            call_id: call.call_id,
            island_id: call.island_id,
            node_a: self.node_a,
            node_b: self.node_b,
            centre_reference_s: call.call_onset_reference_s.unwrap_or(call.centre_reference_s),
            tdoa_s: self.tdoa_s,
            tdoa_sigma_s: self.tdoa_sigma_s,
            baseline_m: self.baseline_m,
            baseline_sigma_m: self.baseline_sigma_m,
            cone_angle_rad: self.cone.cone_angle_rad,
            cone_sigma_rad: self.cone.cone_sigma_rad,
            nearer_node: self.nearer_node(),
            contributing_onset_frames: u16::try_from(self.contributing_onset_frames).unwrap_or(u16::MAX),
            species_belief: call.species_belief.clone(),
            bird_entity_id,
            call_onset_reference_time_ns: call.call_onset_reference_s.map(reference_seconds_to_ns),
            first_detected_onset_offset_s,
        }
    }
}

/// The couple path of a two-clip call: the localizer's pair TDOA, both
/// clocks' σ at the call, the live chirp-ranged baseline, then the cone.
pub fn estimate_couple_bearing(
    request: &CallLocalizationRequest,
    call_band: FrequencyBandHz,
    ctx: &CallContext<'_>,
    localizer: &dyn ClipSetLocalizer,
) -> Result<CoupleBearingEstimate, String> {
    let config = &ctx.config.couple_bearing;
    let measurement = localizer.measure_couple_tdoa(request, call_band, config)?;
    let clock_variance: f64 = request
        .clips
        .iter()
        .filter(|clip| clip.node_id == measurement.node_a || clip.node_id == measurement.node_b)
        .map(|clip| clip.clock.offset_sigma_s.powi(2))
        .sum();
    let tdoa_sigma_s = (measurement.pick_sigma_s.powi(2) + clock_variance).sqrt();
    let (baseline_m, baseline_sigma_m) = ctx
        .engine
        .pair_baseline_m(measurement.node_a, measurement.node_b, &ctx.config.island_sync)
        .ok_or("no chirp-ranged baseline for the couple")?;
    let cone = cone_from_tdoa(measurement.tdoa_s, tdoa_sigma_s, baseline_m, baseline_sigma_m, ctx.config.island_sync.sound_speed_mps, config)?;
    Ok(CoupleBearingEstimate {
        node_a: measurement.node_a,
        node_b: measurement.node_b,
        tdoa_s: measurement.tdoa_s,
        tdoa_sigma_s,
        baseline_m,
        baseline_sigma_m,
        cone,
        contributing_onset_frames: measurement.contributing_onset_frames,
        first_detected_onset_reference_s: measurement.first_detected_onset_reference_s,
    })
}

/// Reference-clock seconds as the integer ns logged records carry.
pub fn reference_seconds_to_ns(reference_s: f64) -> i64 {
    const NANOSECONDS_PER_SECOND: f64 = 1e9;
    (reference_s * NANOSECONDS_PER_SECOND).round() as i64
}

#[cfg(test)]
#[path = "couple_bearing_tests.rs"]
mod tests;

//! The couple TDOA measurement: which band the picks run over, one GCC-PHAT
//! pick per onset curve, and their robust combination with an honest σ.
//!
//! Onset frames of one call are not independent draws: they share the
//! propagation path, so a cycle slip or a strong multipath arrival biases
//! every frame alike and the frames agree on the wrong lag. The combined σ
//! therefore carries three terms beyond the inliers' spread:
//! - the spread's standard error uses at most a few effective frames
//!   (design effect), never √n of correlated frames;
//! - picks the inlier gate rejected still count when they carry a real share
//!   of the weight (the frames disagree; the inlier cluster may be the wrong
//!   one);
//! - a narrowband call whose next carrier cycle correlates almost as well as
//!   the picked one is ambiguous by about one carrier period.

use std::fmt;

use crate::onset_clustering::frame_correlation::PairCorrelationCurve;
use crate::onset_clustering::OnsetClusteringConfig;
use crate::protocol::wire_codes::FrequencyBandHz;

use super::couple_bearing::CoupleBearingConfig;

/// Standard-deviation scale of a median absolute deviation (Gaussian).
const MEDIAN_ABSOLUTE_DEVIATION_TO_SIGMA: f64 = 1.4826;
/// The adjacent carrier cycle is searched between these fractions of a
/// period from the picked peak (its neighbours sit at one period).
const ADJACENT_CYCLE_SEARCH_PERIODS: (f64, f64) = (0.5, 1.5);

/// Why a Stage-1 call band cannot drive a couple TDOA.
#[derive(Debug, Clone, PartialEq)]
pub enum CoupleCallBandError {
    /// Non-finite or inverted Stage-1 band.
    InvalidCallBand { low_hz: f64, high_hz: f64 },
    /// The (widened) call band overlaps the onset band by less than the
    /// minimum width: the call is outside what the clips can resolve.
    OutsideOnsetBand { low_hz: f64, high_hz: f64, onset_min_hz: f64, onset_max_hz: f64 },
}

impl fmt::Display for CoupleCallBandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCallBand { low_hz, high_hz } => write!(formatter, "invalid Stage-1 call band {low_hz}–{high_hz} Hz"),
            Self::OutsideOnsetBand { low_hz, high_hz, onset_min_hz, onset_max_hz } => {
                write!(formatter, "call band {low_hz:.0}–{high_hz:.0} Hz is outside the onset band {onset_min_hz:.0}–{onset_max_hz:.0} Hz")
            }
        }
    }
}

/// The onset configuration for a couple: the full pipeline's, limited to the
/// call's Stage-1 band plus `call_band_margin_hz`, at most
/// `maximum_call_band_width_hz` wide (about the band's centre) so a broadband
/// trigger cannot reopen the post-detection chirp round's broadband onsets.
/// Sub-bands keep the full pipeline's width.
pub fn couple_onset_config(
    full_band: &OnsetClusteringConfig,
    call_band: FrequencyBandHz,
    config: &CoupleBearingConfig,
) -> Result<OnsetClusteringConfig, CoupleCallBandError> {
    let (call_low_hz, call_high_hz) = (f64::from(call_band.low_hz), f64::from(call_band.high_hz));
    if !call_low_hz.is_finite() || !call_high_hz.is_finite() || call_low_hz > call_high_hz {
        return Err(CoupleCallBandError::InvalidCallBand { low_hz: call_low_hz, high_hz: call_high_hz });
    }
    let mut low_hz = call_low_hz - config.call_band_margin_hz;
    let mut high_hz = call_high_hz + config.call_band_margin_hz;
    if high_hz - low_hz > config.maximum_call_band_width_hz {
        let centre_hz = (low_hz + high_hz) / 2.0;
        low_hz = centre_hz - config.maximum_call_band_width_hz / 2.0;
        high_hz = centre_hz + config.maximum_call_band_width_hz / 2.0;
    }
    let band_min_hz = low_hz.max(full_band.band_min_hz);
    let band_max_hz = high_hz.min(full_band.band_max_hz);
    if band_max_hz - band_min_hz < config.minimum_call_band_width_hz {
        return Err(CoupleCallBandError::OutsideOnsetBand {
            low_hz: call_low_hz,
            high_hz: call_high_hz,
            onset_min_hz: full_band.band_min_hz,
            onset_max_hz: full_band.band_max_hz,
        });
    }
    let band_fraction = (band_max_hz - band_min_hz) / (full_band.band_max_hz - full_band.band_min_hz);
    let mut onset_config = full_band.clone();
    onset_config.band_min_hz = band_min_hz;
    onset_config.band_max_hz = band_max_hz;
    onset_config.subband_count = ((full_band.subband_count as f64 * band_fraction).round() as usize).max(config.minimum_call_subband_count);
    Ok(onset_config)
}

/// One onset frame's pick: τ = arrival(A) − arrival(B), its peak value, and
/// how well the neighbouring carrier cycle correlates (relative to the peak).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairTdoaPick {
    pub tdoa_s: f64,
    pub peak_value: f64,
    /// Best fine-structure local maximum about one carrier period from the
    /// pick, over the pick's value (0 when there is none).
    pub adjacent_cycle_peak_ratio: f64,
    /// 1 / the curve's centre frequency (0 when unknown).
    pub carrier_period_s: f64,
}

impl PairTdoaPick {
    /// A pick with no cycle-ambiguity information (an unambiguous curve).
    pub fn unambiguous(tdoa_s: f64, peak_value: f64) -> Self {
        Self { tdoa_s, peak_value, adjacent_cycle_peak_ratio: 0.0, carrier_period_s: 0.0 }
    }
}

/// The frame's GCC-PHAT peak read as arrival(`sensor_a`) − arrival(other).
pub fn pick_from_curve(curve: &PairCorrelationCurve, sensor_a: &str) -> PairTdoaPick {
    let coarse_index = curve.values.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(index, _)| index);
    let coarse_lag_s = curve.lags_s.get(coarse_index).copied().unwrap_or(0.0);
    let (lag_s, peak_value) = curve.fine_peak_lag_near(coarse_lag_s, f64::INFINITY);
    // Curve lag > 0: the searched sensor later than the template sensor.
    let tdoa_s = if curve.sensor_a == sensor_a { -lag_s } else { lag_s };
    let carrier_period_s = if curve.centre_frequency_hz > 0.0 { 1.0 / curve.centre_frequency_hz } else { 0.0 };
    PairTdoaPick { tdoa_s, peak_value, adjacent_cycle_peak_ratio: adjacent_cycle_peak_ratio(curve, lag_s, peak_value, carrier_period_s), carrier_period_s }
}

fn adjacent_cycle_peak_ratio(curve: &PairCorrelationCurve, picked_lag_s: f64, peak_value: f64, carrier_period_s: f64) -> f64 {
    let fine = &curve.fine_values;
    if carrier_period_s <= 0.0 || peak_value <= 0.0 || fine.len() < 3 {
        return 0.0;
    }
    let (nearest, farthest) = (ADJACENT_CYCLE_SEARCH_PERIODS.0 * carrier_period_s, ADJACENT_CYCLE_SEARCH_PERIODS.1 * carrier_period_s);
    (1..fine.len() - 1)
        .filter(|&index| fine[index] > fine[index - 1] && fine[index] >= fine[index + 1])
        .filter(|&index| (nearest..=farthest).contains(&(curve.lags_s[index] - picked_lag_s).abs()))
        .map(|index| fine[index] / peak_value)
        .fold(0.0, f64::max)
}

/// A combined couple TDOA and the parts of its σ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombinedPairTdoa {
    pub tdoa_s: f64,
    /// √(spread² + disagreement² + cycle ambiguity²).
    pub sigma_s: f64,
    pub contributing_onset_frames: usize,
    /// Inliers' standard error over at most the effective frame count, floored.
    pub spread_sigma_s: f64,
    /// Rejected picks' weighted RMS distance, when they carry enough weight.
    pub disagreement_sigma_s: f64,
    /// Carrier-cycle ambiguity of the inliers (weighted median).
    pub cycle_ambiguity_sigma_s: f64,
}

/// Weighted median + MAD inlier set, then the inliers' weighted mean and
/// the honest σ described in the module doc. `None` when too few picks qualify.
pub fn combine_pair_picks(picks: &[PairTdoaPick], config: &CoupleBearingConfig) -> Option<CombinedPairTdoa> {
    let usable: Vec<PairTdoaPick> =
        picks.iter().copied().filter(|pick| pick.tdoa_s.is_finite() && pick.peak_value >= config.minimum_pair_peak_value).collect();
    let minimum_frames = config.minimum_contributing_onset_frames.max(1);
    if usable.len() < minimum_frames {
        return None;
    }
    let median = weighted_median(usable.iter().map(|pick| (pick.tdoa_s, pick.peak_value)).collect())?;
    let deviation = weighted_median(usable.iter().map(|pick| ((pick.tdoa_s - median).abs(), pick.peak_value)).collect())?;
    let half_width = (config.pick_inlier_sigma_multiple * MEDIAN_ABSOLUTE_DEVIATION_TO_SIGMA * deviation).max(2.0 * config.pick_sigma_floor_s);
    let (inliers, rejected): (Vec<PairTdoaPick>, Vec<PairTdoaPick>) =
        usable.iter().copied().partition(|pick| (pick.tdoa_s - median).abs() <= half_width);
    if inliers.len() < minimum_frames {
        return None;
    }
    let inlier_weight: f64 = inliers.iter().map(|pick| pick.peak_value).sum();
    let mean = inliers.iter().map(|pick| pick.tdoa_s * pick.peak_value).sum::<f64>() / inlier_weight;
    let spread_sigma_s = if inliers.len() > 1 {
        let variance = inliers.iter().map(|pick| pick.peak_value * (pick.tdoa_s - mean).powi(2)).sum::<f64>() / inlier_weight;
        let effective_frames = (inliers.len() as f64).min(config.maximum_effective_independent_onset_frames.max(1.0));
        (variance / effective_frames).sqrt()
    } else {
        0.0
    }
    .max(config.pick_sigma_floor_s);
    let total_weight = inlier_weight + rejected.iter().map(|pick| pick.peak_value).sum::<f64>();
    let rejected_squared_distance: f64 = rejected.iter().map(|pick| pick.peak_value * (pick.tdoa_s - mean).powi(2)).sum();
    let rejected_weight_fraction = 1.0 - inlier_weight / total_weight;
    let disagreement_sigma_s = if rejected_weight_fraction >= config.disagreement_minimum_rejected_weight_fraction {
        (rejected_squared_distance / total_weight).sqrt()
    } else {
        0.0
    };
    let cycle_ambiguity_sigma_s =
        weighted_median(inliers.iter().map(|pick| (cycle_ambiguity_sigma_s(pick, config), pick.peak_value)).collect()).unwrap_or(0.0);
    Some(CombinedPairTdoa {
        tdoa_s: mean,
        sigma_s: (spread_sigma_s.powi(2) + disagreement_sigma_s.powi(2) + cycle_ambiguity_sigma_s.powi(2)).sqrt(),
        contributing_onset_frames: inliers.len(),
        spread_sigma_s,
        disagreement_sigma_s,
        cycle_ambiguity_sigma_s,
    })
}

/// Ambiguity grows linearly from 0 at `cycle_ambiguity_minimum_peak_ratio`
/// to `cycle_ambiguity_sigma_carrier_periods` periods when the adjacent cycle
/// correlates as well as the pick.
fn cycle_ambiguity_sigma_s(pick: &PairTdoaPick, config: &CoupleBearingConfig) -> f64 {
    let floor = config.cycle_ambiguity_minimum_peak_ratio;
    if pick.carrier_period_s <= 0.0 || floor >= 1.0 {
        return 0.0;
    }
    let strength = ((pick.adjacent_cycle_peak_ratio - floor) / (1.0 - floor)).clamp(0.0, 1.0);
    strength * config.cycle_ambiguity_sigma_carrier_periods * pick.carrier_period_s
}

fn weighted_median(mut values: Vec<(f64, f64)>) -> Option<f64> {
    values.retain(|(_, weight)| *weight > 0.0);
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = values.iter().map(|(_, weight)| weight).sum::<f64>() / 2.0;
    let mut cumulative = 0.0;
    values.iter().find(|(_, weight)| {
        cumulative += weight;
        cumulative >= half
    }).map(|(value, _)| *value)
}

#[cfg(test)]
#[path = "couple_tdoa_picks_tests.rs"]
mod tests;

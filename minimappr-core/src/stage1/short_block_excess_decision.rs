//! Short-block excess decision (plan package 2A, impulse family): the
//! loudest short block of a frame judged against the node floor, reported as
//! its own sub-decision with its own evidence (not OR'd invisibly into the
//! frame decision). Mirrored by `minimappr/core/short_block_excess_decision.py`;
//! both languages read `tests/fixtures/impulse_detector_family_cases.json`.
//!
//! Why separate: a 12-30 ms transient inside a 20 ms frame (or straddling
//! two) is diluted by the frame's quiet remainder, so the frame decision
//! misses it while its loudest 5 ms block stands well over the floor. The
//! impulse family opens a trigger from this decision alone; the broadband
//! short-block OR consumes the same decision.
//!
//! Warm-up seeding: the block fluctuation allowance (slow mean of the block
//! excess over non-firing frames) used to start at 0 dB and converge on the
//! floor's 20 s rise constant, so rain clicks met a bare `snr_db` bar for tens
//! of seconds (19 startup false triggers in 30 s vs 6 without blocks). It is a
//! running mean until it has been fed `rise_seconds` of frames
//! (`bootstrapped_excess_smoothing`), so it holds the site's real block
//! fluctuation by the end of the 1 s warm-up: rain stays calm from the start
//! while an early chip meets the converged bar, not an inflated one.

const DECIBELS_PER_AMPLITUDE_DECADE: f64 = 20.0;
const MINIMUM_TIME_CONSTANT_SECONDS: f64 = 1e-9;

pub fn one_pole_smoothing(step_seconds: f64, time_constant_seconds: f64) -> f64 {
    1.0 - (-step_seconds / time_constant_seconds.max(MINIMUM_TIME_CONSTANT_SECONDS)).exp()
}

/// Smoothing of a slow excess mean fed `fed_seconds` (this step included):
/// the running mean's `step / fed` until the one-pole constant takes over.
pub fn bootstrapped_excess_smoothing(step_seconds: f64, time_constant_seconds: f64, fed_seconds: f64) -> f64 {
    let one_pole = one_pole_smoothing(step_seconds, time_constant_seconds);
    if fed_seconds <= 0.0 {
        return one_pole;
    }
    one_pole.max((step_seconds / fed_seconds).min(1.0))
}

pub fn level_db(rms: f64, minimum_rms: f64) -> f64 {
    DECIBELS_PER_AMPLITUDE_DECADE * rms.max(minimum_rms).log10()
}

pub fn rms_from_db(decibels: f64) -> f64 {
    10f64.powf(decibels / DECIBELS_PER_AMPLITUDE_DECADE)
}

/// Evidence of one frame's short-block test, against the floor *before* the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortBlockExcessDecision {
    pub fired: bool,
    pub block_level_db: f64,
    pub floor_db: f64,
    /// `snr_db` + `fluctuation_multiplier` x the block fluctuation mean.
    pub required_excess_db: f64,
    pub warmed_up: bool,
}

impl ShortBlockExcessDecision {
    pub fn excess_db(&self) -> f64 {
        self.block_level_db - self.floor_db
    }

    /// Block RMS this frame had to reach (the onset scan's level).
    pub fn trigger_level_rms(&self) -> f64 {
        rms_from_db(self.floor_db + self.required_excess_db)
    }
}

/// The relative-trigger parameters the block test uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortBlockExcessParameters {
    pub snr_db: f64,
    pub fluctuation_multiplier: f64,
    pub minimum_rms: f64,
}

pub fn decide_short_block_excess(
    peak_short_block_rms: f64,
    floor_db: f64,
    mean_short_block_excess_db: f64,
    warmed_up: bool,
    parameters: ShortBlockExcessParameters,
) -> ShortBlockExcessDecision {
    let block_level_db = level_db(peak_short_block_rms, parameters.minimum_rms);
    let required_excess_db = parameters.snr_db + parameters.fluctuation_multiplier * mean_short_block_excess_db;
    let fired = warmed_up
        && peak_short_block_rms > parameters.minimum_rms
        && block_level_db - floor_db >= required_excess_db;
    ShortBlockExcessDecision { fired, block_level_db, floor_db, required_excess_db, warmed_up }
}

fn mean_square(samples: &[f32]) -> f64 {
    samples.iter().map(|sample| f64::from(*sample) * f64::from(*sample)).sum::<f64>() / samples.len() as f64
}

/// Seconds from the frame's first sample to the first short block whose
/// strongest channel reaches `level_rms` (blocks tiled as in
/// `peak_short_block_rms`: from sample 0, plus one tail block ending at the
/// last sample). A frame whose block fired has such a block; the loudest block
/// answers only when float rounding hides it. `None` for an empty frame.
pub fn short_block_onset_offset_seconds<C: AsRef<[f32]>>(
    channels: &[C],
    sample_rate_hz: f64,
    block_samples: usize,
    level_rms: f64,
) -> Option<f64> {
    let frame_samples = channels.iter().map(|channel| channel.as_ref().len()).max().unwrap_or(0);
    if frame_samples == 0 || !(sample_rate_hz > 0.0) {
        return None;
    }
    let block_samples = block_samples.clamp(1, frame_samples);
    let mut starts: Vec<usize> = (0..=frame_samples - block_samples).step_by(block_samples).collect();
    if frame_samples % block_samples != 0 {
        starts.push(frame_samples - block_samples);
    }
    let level_mean_square = level_rms * level_rms;
    let mut loudest: Option<(usize, f64)> = None;
    for start in starts {
        let block_mean_square = channels
            .iter()
            .filter_map(|channel| {
                let samples = channel.as_ref();
                (start + block_samples <= samples.len()).then(|| mean_square(&samples[start..start + block_samples]))
            })
            .fold(0.0_f64, f64::max);
        if block_mean_square >= level_mean_square {
            return Some(start as f64 / sample_rate_hz);
        }
        if loudest.map_or(true, |(_, loudest_mean_square)| block_mean_square > loudest_mean_square) {
            loudest = Some((start, block_mean_square));
        }
    }
    loudest.map(|(start, _)| start as f64 / sample_rate_hz)
}

#[cfg(test)]
#[path = "short_block_excess_decision_tests.rs"]
mod short_block_excess_decision_tests;

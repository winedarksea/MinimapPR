//! Do a node's microphones hear the same sound? Same arithmetic, constants
//! and thresholds as the reference Python implementation
//! (`minimappr/core/cross_channel_similarity.py`), held together by a shared
//! parity fixture.
//!
//! Self-noise and rain clicks are independent per microphone; a real sound
//! reaches all of them within the array's travel time. A pair's score is the
//! peak of its normalized cross-correlation over the lags its spacing allows,
//! per band, on one ~80 ms window. A node's band score is the weakest pair of
//! its best three microphones (its best pair with fewer than four live ones),
//! so one dead or noisy microphone does not block a node. Two microphones are
//! not compared: with one pair, echo hides too many real calls. Any band may
//! pass, each against its own threshold (the measured noise maximum plus a
//! margin).

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use num_complex::Complex64;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub const SIMILARITY_WINDOW_SECONDS: f64 = 0.080;
/// Slower than any outdoor air, so cold never makes the true lag fall outside the search.
pub const SLOWEST_SOUND_SPEED_MPS: f64 = 300.0;
/// About 8 cm: keeps a small array usable when its entered offsets are a little wrong or missing.
pub const MINIMUM_PAIR_LAG_SECONDS: f64 = 0.000_25;
/// Fades the window ends so out-of-band energy does not leak into a band.
const EDGE_TAPER_SECONDS: f64 = 0.001;
/// Digital silence (-100 dBFS, as the relative trigger's `minimum_rms`): a
/// channel at or under it is dead. A PCM16 step (3.1e-5) would be too high, a
/// quiet site's microphones sit at 2.5e-5. Absolute, so that one very loud
/// faulty microphone cannot make the healthy ones look dead.
const DEAD_CHANNEL_MAXIMUM_RMS: f64 = 1.0e-5;
pub const MINIMUM_COMPARED_CHANNELS: usize = 3;
/// Finds the loudest part of a long frame; a chip spans at least two.
const LOUDEST_PART_BLOCK_SECONDS: f64 = 0.005;
/// Pairs grow with the square of the channel count; eight microphones are enough to agree.
pub const MAX_COMPARED_CHANNELS: usize = 8;
/// From this many live microphones on, three must agree; below it, two.
const THREE_CHANNEL_AGREEMENT_MIN_CHANNELS: usize = 4;
/// Correlation lag step: at least this many points per cycle of the band's top frequency.
const LAG_POINTS_PER_CYCLE: usize = 4;
const MAX_NYQUIST_FRACTION: f64 = 0.95;
/// Upper pair lag of each threshold column; a wider array uses the last one.
const LAG_CLASS_MAX_SECONDS: [f64; 3] = [0.0005, 0.004, 0.020];
pub const SIMILARITY_BAND_COUNT: usize = 3;

struct SimilarityBand {
    low_hz: f64,
    high_hz: f64,
    /// Per agreement class, one threshold per `LAG_CLASS_MAX_SECONDS` entry:
    /// two of two or three live microphones, three of four, three of five to eight.
    two_agree_thresholds: [f64; 3],
    three_of_four_thresholds: [f64; 3],
    three_of_many_thresholds: [f64; 3],
}

impl SimilarityBand {
    fn threshold(&self, live_channel_count: usize, lag_class: usize) -> f64 {
        let thresholds = match live_channel_count.cmp(&THREE_CHANNEL_AGREEMENT_MIN_CHANNELS) {
            Ordering::Less => &self.two_agree_thresholds,
            Ordering::Equal => &self.three_of_four_thresholds,
            Ordering::Greater => &self.three_of_many_thresholds,
        };
        thresholds[lag_class]
    }
}

const SIMILARITY_BANDS: [SimilarityBand; SIMILARITY_BAND_COUNT] = [
    SimilarityBand {
        low_hz: 100.0,
        high_hz: 500.0,
        two_agree_thresholds: [0.90, 0.95, 0.97],
        three_of_four_thresholds: [0.62, 0.77, 0.90],
        three_of_many_thresholds: [0.80, 0.85, 0.90],
    },
    SimilarityBand {
        low_hz: 1000.0,
        high_hz: 8000.0,
        two_agree_thresholds: [0.48, 0.56, 0.62],
        three_of_four_thresholds: [0.28, 0.32, 0.43],
        three_of_many_thresholds: [0.33, 0.38, 0.45],
    },
    SimilarityBand {
        low_hz: 100.0,
        high_hz: 16000.0,
        two_agree_thresholds: [0.36, 0.40, 0.48],
        three_of_four_thresholds: [0.20, 0.23, 0.28],
        three_of_many_thresholds: [0.25, 0.28, 0.32],
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityDecision {
    /// Also true for fewer than `MINIMUM_COMPARED_CHANNELS` channels (not
    /// compared). False when a larger node has fewer than two live ones: a lone
    /// channel is no agreement, and a fault looks just like it.
    pub same_sound: bool,
    pub live_channel_count: usize,
    /// `None` for a band above the sample rate's reach.
    pub band_scores: [Option<f64>; SIMILARITY_BAND_COUNT],
    pub band_thresholds: [f64; SIMILARITY_BAND_COUNT],
}

/// Longest possible arrival difference between two microphones.
pub fn pair_max_lag_seconds(first_position_m: [f64; 3], second_position_m: [f64; 3]) -> f64 {
    let distance_m = first_position_m
        .iter()
        .zip(second_position_m)
        .map(|(first, second)| (first - second).powi(2))
        .sum::<f64>()
        .sqrt();
    (distance_m / SLOWEST_SOUND_SPEED_MPS).max(MINIMUM_PAIR_LAG_SECONDS)
}

/// Above digital silence once its mean is removed.
pub fn channel_is_live(samples: &[f32]) -> bool {
    centred_with_rms(samples.iter().copied()).1 > DEAD_CHANNEL_MAXIMUM_RMS
}

/// Sample range of `audio` (channels of equal length) to score for the loud
/// frame `loud`. `hold_seconds`: how long its sound may take to cross the
/// array; nothing later is scored, it cannot be this frame's sound. A frame
/// that fits is scored whole, with the audio before it. In a longer one the
/// window keeps its length and goes to the loudest part: grown to the frame,
/// it would bury a short call in noise, and trying several would give noise
/// more chances. "Loudest" follows the median live channel, each at its
/// highest within the crossing time, so a click on one microphone does not
/// attract the window.
pub fn similarity_window_bounds(
    audio: &[Vec<f32>],
    sample_rate_hz: f64,
    loud: Range<usize>,
    hold_seconds: f64,
) -> Range<usize> {
    let sample_count = audio.first().map_or(0, Vec::len);
    let shortest = (SIMILARITY_WINDOW_SECONDS * sample_rate_hz).round() as usize;
    let hold = (hold_seconds * sample_rate_hz).round() as usize;
    let frame_and_hold = loud.len() + hold;
    let window = frame_and_hold.clamp(shortest, shortest + hold);
    let heard_everywhere = sample_count.min(loud.end + hold);
    if frame_and_hold <= window {
        return heard_everywhere.saturating_sub(window)..heard_everywhere;
    }
    let searched = loud.start..heard_everywhere;
    let measured: Vec<(Vec<f64>, f64)> =
        audio.iter().map(|channel| centred_with_rms(channel[searched.clone()].iter().copied())).collect();
    let any_live = measured.iter().any(|(_, rms)| *rms > DEAD_CHANNEL_MAXIMUM_RMS);
    let block = ((LOUDEST_PART_BLOCK_SECONDS * sample_rate_hz).round() as usize).max(1);
    let crossing_blocks = hold.div_ceil(block);
    let highest_within_crossing: Vec<Vec<f64>> = measured
        .iter()
        .filter(|(_, rms)| !any_live || *rms > DEAD_CHANNEL_MAXIMUM_RMS)
        .map(|(centred, _)| {
            let energy: Vec<f64> =
                centred.chunks(block).map(|samples| samples.iter().map(|sample| sample * sample).sum()).collect();
            (0..energy.len())
                .map(|first| energy[first..energy.len().min(first + crossing_blocks + 1)].iter().copied().fold(0.0, f64::max))
                .collect()
        })
        .collect();
    let mut loudest = (0, -1.0);
    for index in 0..highest_within_crossing.first().map_or(0, Vec::len) {
        let mut levels: Vec<f64> = highest_within_crossing.iter().map(|channel| channel[index]).collect();
        let middle_channel = (levels.len() - 1) / 2;
        let level = *levels.select_nth_unstable_by(middle_channel, f64::total_cmp).1;
        if level > loudest.1 {
            loudest = (index, level);
        }
    }
    let centre = loud.start + loudest.0 * block + (crossing_blocks + 1) * block / 2;
    let start = centre.saturating_sub(window / 2).min(heard_everywhere.saturating_sub(window));
    start..heard_everywhere.min(start + window)
}

/// Keeps its FFT plans between calls.
pub struct CrossChannelSimilarity {
    planner: RealFftPlanner<f64>,
}

impl Default for CrossChannelSimilarity {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossChannelSimilarity {
    pub fn new() -> Self {
        Self {
            planner: RealFftPlanner::new(),
        }
    }

    /// `window`: channels of equal length (`similarity_window_bounds`; a shorter
    /// one is not compared). `positions_m`: one per channel, any common frame.
    pub fn decide_same_sound(
        &mut self,
        window: &[Vec<f32>],
        sample_rate_hz: f64,
        positions_m: &[[f64; 3]],
    ) -> SimilarityDecision {
        let sample_count = window.iter().map(Vec::len).max().unwrap_or(0);
        let live = live_channels(window, positions_m, sample_count);
        let mut decision = SimilarityDecision {
            same_sound: true,
            live_channel_count: live.len(),
            band_scores: [None; SIMILARITY_BAND_COUNT],
            band_thresholds: [1.0; SIMILARITY_BAND_COUNT],
        };
        if window.len() < MINIMUM_COMPARED_CHANNELS {
            return decision;
        }
        decision.same_sound = false;
        if live.len() < 2 {
            return decision;
        }
        let pairs: Vec<(usize, usize, f64)> = (0..live.len())
            .flat_map(|first| ((first + 1)..live.len()).map(move |second| (first, second)))
            .map(|(first, second)| {
                (first, second, pair_max_lag_seconds(live[first].position_m, live[second].position_m))
            })
            .collect();
        let longest_lag_seconds = pairs.iter().map(|pair| pair.2).fold(0.0, f64::max);
        let fft_size =
            (sample_count + (longest_lag_seconds * sample_rate_hz).ceil() as usize).next_power_of_two();
        let forward = self.planner.plan_fft_forward(fft_size);
        let taper = edge_taper(sample_count, sample_rate_hz);
        let spectra: Vec<Vec<Complex64>> = live
            .iter()
            .map(|channel| tapered_spectrum(&channel.centred, &taper, fft_size, forward.as_ref()))
            .collect();
        let three_must_agree = live.len() >= THREE_CHANNEL_AGREEMENT_MIN_CHANNELS;
        let lag_class = LAG_CLASS_MAX_SECONDS
            .iter()
            .position(|limit| longest_lag_seconds <= *limit)
            .unwrap_or(LAG_CLASS_MAX_SECONDS.len() - 1);
        for (index, band) in SIMILARITY_BANDS.iter().enumerate() {
            let threshold = band.threshold(live.len(), lag_class);
            decision.band_thresholds[index] = threshold;
            let score = self
                .pair_scores(&spectra, &pairs, band, sample_rate_hz, fft_size)
                .map(|scores| agreement_score(&scores, live.len(), three_must_agree));
            decision.band_scores[index] = score;
            decision.same_sound |= score.is_some_and(|score| score >= threshold);
        }
        decision
    }

    /// Channel x channel matrix of peak normalized correlations in `band`.
    fn pair_scores(
        &mut self,
        spectra: &[Vec<Complex64>],
        pairs: &[(usize, usize, f64)],
        band: &SimilarityBand,
        sample_rate_hz: f64,
        fft_size: usize,
    ) -> Option<[[f64; MAX_COMPARED_CHANNELS]; MAX_COMPARED_CHANNELS]> {
        let bins_per_hz = fft_size as f64 / sample_rate_hz;
        let high_hz = band.high_hz.min(0.5 * MAX_NYQUIST_FRACTION * sample_rate_hz);
        let first_bin = (band.low_hz * bins_per_hz).ceil() as usize;
        let last_bin = (high_hz * bins_per_hz).floor() as usize;
        if last_bin <= first_bin {
            return None;
        }
        let amplitudes: Vec<f64> = spectra
            .iter()
            .map(|spectrum| spectrum[first_bin..=last_bin].iter().map(Complex64::norm_sqr).sum::<f64>().sqrt())
            .collect();
        // Only as many correlation points as the band needs, not the whole FFT size.
        let lag_count = (LAG_POINTS_PER_CYCLE * last_bin).next_power_of_two();
        let lag_rate_hz = lag_count as f64 / bins_per_hz;
        let inverse: Arc<dyn ComplexToReal<f64>> = self.planner.plan_fft_inverse(lag_count);
        let mut cross = inverse.make_input_vec();
        let mut correlation = inverse.make_output_vec();
        let mut scratch = inverse.make_scratch_vec();
        let mut scores = [[-1.0; MAX_COMPARED_CHANNELS]; MAX_COMPARED_CHANNELS];
        for &(first, second, max_lag_seconds) in pairs {
            let scale = amplitudes[first] * amplitudes[second];
            // The inverse transform is unnormalized: half of it is the one-sided sum.
            let gain = if scale > 0.0 { 0.5 / scale } else { 0.0 };
            cross.fill(Complex64::new(0.0, 0.0));
            for bin in first_bin..=last_bin {
                cross[bin] = spectra[first][bin] * spectra[second][bin].conj() * gain;
            }
            if inverse.process_with_scratch(&mut cross, &mut correlation, &mut scratch).is_err() {
                continue;
            }
            let lag_limit = ((max_lag_seconds * lag_rate_hz).ceil() as usize).min(lag_count / 2 - 1);
            let peak = correlation[..=lag_limit]
                .iter()
                .chain(&correlation[lag_count - lag_limit..])
                .copied()
                .fold(-1.0, f64::max);
            scores[first][second] = peak;
        }
        Some(scores)
    }
}

struct LiveChannel {
    centred: Vec<f64>,
    position_m: [f64; 3],
}

fn centred_with_rms(samples: impl ExactSizeIterator<Item = f32> + Clone) -> (Vec<f64>, f64) {
    let count = samples.len().max(1) as f64;
    let mean = samples.clone().map(f64::from).sum::<f64>() / count;
    let centred: Vec<f64> = samples.map(|sample| f64::from(sample) - mean).collect();
    let rms = (centred.iter().map(|sample| sample * sample).sum::<f64>() / count).sqrt();
    (centred, rms)
}

/// The first `MAX_COMPARED_CHANNELS` live channels.
fn live_channels(window: &[Vec<f32>], positions_m: &[[f64; 3]], sample_count: usize) -> Vec<LiveChannel> {
    window
        .iter()
        .zip(positions_m)
        .filter(|(channel, _)| sample_count > 0 && channel.len() == sample_count)
        .filter_map(|(channel, position_m)| {
            let (centred, rms) = centred_with_rms(channel.iter().copied());
            (rms > DEAD_CHANNEL_MAXIMUM_RMS).then_some(LiveChannel { centred, position_m: *position_m })
        })
        .take(MAX_COMPARED_CHANNELS)
        .collect()
}

fn agreement_score(
    scores: &[[f64; MAX_COMPARED_CHANNELS]; MAX_COMPARED_CHANNELS],
    channel_count: usize,
    three_must_agree: bool,
) -> f64 {
    let mut best = -1.0_f64;
    for first in 0..channel_count {
        for second in (first + 1)..channel_count {
            if !three_must_agree {
                best = best.max(scores[first][second]);
                continue;
            }
            for third in (second + 1)..channel_count {
                best = best.max(scores[first][second].min(scores[first][third]).min(scores[second][third]));
            }
        }
    }
    best
}

fn tapered_spectrum(
    centred: &[f64],
    taper: &[f64],
    fft_size: usize,
    forward: &dyn RealToComplex<f64>,
) -> Vec<Complex64> {
    let mut input = forward.make_input_vec();
    for ((slot, sample), gain) in input.iter_mut().zip(centred).zip(taper) {
        *slot = sample * gain;
    }
    let mut spectrum = forward.make_output_vec();
    debug_assert_eq!(input.len(), fft_size);
    // Lengths come from the plan itself, so this cannot fail; a failure would leave zeros (no agreement).
    let _ = forward.process(&mut input, &mut spectrum);
    spectrum
}

fn edge_taper(sample_count: usize, sample_rate_hz: f64) -> Vec<f64> {
    let edge = ((EDGE_TAPER_SECONDS * sample_rate_hz) as usize).max(1).min(sample_count / 2);
    let mut taper = vec![1.0; sample_count];
    for index in 0..edge {
        let gain = 0.5 - 0.5 * (std::f64::consts::PI * (index as f64 + 0.5) / edge as f64).cos();
        taper[index] = gain;
        taper[sample_count - 1 - index] = gain;
    }
    taper
}

#[cfg(test)]
#[path = "cross_channel_similarity_tests.rs"]
mod cross_channel_similarity_tests;

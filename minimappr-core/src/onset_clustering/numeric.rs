//! NumPy-compatible f64 helpers for onset clustering.
//!
//! The reference Python implementation in the MinimapPR repository is built on
//! NumPy, so these reproduce NumPy's exact formulas (`np.hanning`'s cosine
//! form, linear `np.percentile`, `np.interp`'s exact-knot rule, `np.geomspace`
//! end pinning, `np.arange` length, `irfft` / analytic-signal conventions)
//! rather than the textbook equivalents, which differ in the last bits and can
//! flip argmax or threshold decisions downstream.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

/// Python's `int(round(x))`: round half to even.
pub fn python_round_to_i64(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Python floor division for a positive divisor.
pub fn floor_divide(numerator: i64, divisor: i64) -> i64 {
    numerator.div_euclid(divisor)
}

/// `np.arange(start, stop, step)` (float): `ceil((stop - start) / step)` values.
pub fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let count = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..count)
        .map(|index| start + index as f64 * step)
        .collect()
}

/// `np.linspace(start, stop, count)` with the endpoint pinned.
pub fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    match count {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (stop - start) / (count - 1) as f64;
            let mut values: Vec<f64> = (0..count)
                .map(|index| index as f64 * step + start)
                .collect();
            values[count - 1] = stop;
            values
        }
    }
}

/// `np.geomspace(start, stop, count)` (positive endpoints, pinned exactly).
pub fn geomspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let exponents = linspace(start.log10(), stop.log10(), count);
    let mut values: Vec<f64> = exponents
        .iter()
        .map(|exponent| 10f64.powf(*exponent))
        .collect();
    if let Some(first) = values.first_mut() {
        *first = start;
    }
    if count > 1 {
        values[count - 1] = stop;
    }
    values
}

/// `np.hanning(length)`: `0.5 + 0.5 cos(pi n / (M - 1))`, n = 1-M, 3-M, ..., M-1.
pub fn numpy_hanning(length: usize) -> Vec<f64> {
    match length {
        0 => Vec::new(),
        1 => vec![1.0],
        _ => {
            let denominator = (length - 1) as f64;
            (0..length)
                .map(|index| {
                    let n = 1.0 - length as f64 + 2.0 * index as f64;
                    0.5 + 0.5 * (std::f64::consts::PI * n / denominator).cos()
                })
                .collect()
        }
    }
}

/// Linear-interpolated percentile of unsorted values (`np.percentile`, default method).
pub fn percentile(values: &[f64], percent: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    percentile_of_sorted(&sorted, percent)
}

pub fn percentile_of_sorted(sorted: &[f64], percent: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let virtual_index = percent / 100.0 * (sorted.len() - 1) as f64;
    let lower = virtual_index.floor() as usize;
    let upper = (lower + 1).min(sorted.len() - 1);
    let fraction = virtual_index - lower as f64;
    let below = sorted[lower];
    let above = sorted[upper];
    // NumPy's `_lerp`: switch formula at t >= 0.5 for monotonic rounding.
    let difference = above - below;
    if fraction >= 0.5 {
        above - difference * (1.0 - fraction)
    } else {
        below + difference * fraction
    }
}

/// `np.median`. Selection instead of a full sort: under `total_cmp` the
/// element at rank k (and the largest below it) is the same value a sort puts
/// there, so the result is bit-identical.
pub fn median(values: &[f64]) -> f64 {
    let count = values.len();
    if count == 0 {
        return f64::NAN;
    }
    let mut scratch = values.to_vec();
    let middle = count / 2;
    let (below, upper_middle, _) = scratch.select_nth_unstable_by(middle, f64::total_cmp);
    let upper_middle = *upper_middle;
    if count % 2 == 1 {
        return upper_middle;
    }
    // np.median takes the mean of the two middle values.
    let lower_middle = below
        .iter()
        .copied()
        .max_by(f64::total_cmp)
        .expect("an even, non-empty slice has a lower middle");
    (lower_middle + upper_middle) / 2.0
}

pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Population standard deviation (`np.std`, ddof 0).
pub fn population_std(values: &[f64]) -> f64 {
    let average = mean(values);
    (values
        .iter()
        .map(|value| (value - average).powi(2))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

/// Index of the first maximum (`np.argmax`; NaN-free inputs).
pub fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

/// `np.interp(x, xp, fp, left, right)` for increasing `xp`.
pub fn interp(x: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    let last = xp.len() - 1;
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return left;
    }
    if x > xp[last] {
        return right;
    }
    if x == xp[last] {
        return fp[last];
    }
    let j = last_knot_at_or_below(xp, x);
    if xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// Steps the evenly-spaced guess may walk before falling back to bisection.
const UNIFORM_KNOT_GUESS_MAX_STEPS: usize = 4;

/// Largest j with `xp[j] <= x`, for `xp[0] <= x < xp[last]`. Correlation lags
/// and rfft bins are evenly spaced, so the index is guessed from the mean step
/// and corrected by a short walk: the walk stops only at the unique j with
/// `xp[j] <= x < xp[j + 1]`, so the result is exactly `partition_point`'s.
/// Unevenly spaced knots fall back to bisection.
fn last_knot_at_or_below(xp: &[f64], x: f64) -> usize {
    let last = xp.len() - 1;
    let mean_step = (xp[last] - xp[0]) / last as f64;
    // `as usize` saturates (NaN / negative -> 0, inf -> MAX).
    let mut j = (((x - xp[0]) / mean_step) as usize).min(last - 1);
    for _ in 0..UNIFORM_KNOT_GUESS_MAX_STEPS {
        if xp[j] > x {
            j -= 1; // xp[0] <= x, so j > 0 here
        } else if xp[j + 1] <= x {
            j += 1; // x < xp[last], so j + 1 < last here
        } else {
            return j;
        }
    }
    xp.partition_point(|knot| *knot <= x) - 1
}

/// `np.interp` with edge values held outside the knots.
pub fn interp_clamped(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    interp(x, xp, fp, fp[0], fp[fp.len() - 1])
}

/// `np.fft.rfftfreq(n, 1 / sample_rate)`.
pub fn rfft_frequencies(length: usize, sample_rate_hz: f64) -> Vec<f64> {
    let spacing = 1.0 / (length as f64 * (1.0 / sample_rate_hz));
    (0..length / 2 + 1)
        .map(|bin| bin as f64 * spacing)
        .collect()
}

/// Smallest power of two `>= value` as NumPy computes it (`2 ** ceil(log2(value))`).
pub fn power_of_two_at_least(value: usize) -> usize {
    2usize.pow((value as f64).log2().ceil() as u32)
}

/// Distinct window lengths kept before the window cache is reset (a layout
/// uses a handful: noise segment, template, one search length per baseline).
const MAX_CACHED_WINDOW_LENGTHS: usize = 64;

/// FFT plans, scratch and analysis windows for onset clustering. A fresh one
/// per call is correct; holding one across windows (see
/// `pipeline::OnsetClusteringGeometryCache`) skips re-planning. Sans-IO: no
/// shared state, owned by the caller.
pub struct SpectralTransforms {
    planner: FftPlanner<f64>,
    scratch: Vec<Complex64>,
    hann_windows: BTreeMap<usize, Arc<HannWindow>>,
    tukey_windows: BTreeMap<usize, Arc<[f64]>>,
}

/// `np.hanning(length)` and its energy `sum(w^2)`.
pub struct HannWindow {
    pub weights: Vec<f64>,
    pub energy: f64,
}

impl Default for SpectralTransforms {
    fn default() -> Self {
        Self {
            planner: FftPlanner::new(),
            scratch: Vec::new(),
            hann_windows: BTreeMap::new(),
            tukey_windows: BTreeMap::new(),
        }
    }
}

impl SpectralTransforms {
    fn forward(&mut self, length: usize) -> Arc<dyn Fft<f64>> {
        self.planner.plan_fft_forward(length)
    }

    fn inverse(&mut self, length: usize) -> Arc<dyn Fft<f64>> {
        self.planner.plan_fft_inverse(length)
    }

    /// `process` with a reused scratch buffer (same arithmetic as `process`).
    fn run(&mut self, plan: &Arc<dyn Fft<f64>>, buffer: &mut [Complex64]) {
        let needed = plan.get_inplace_scratch_len();
        if self.scratch.len() < needed {
            self.scratch.resize(needed, Complex64::new(0.0, 0.0));
        }
        plan.process_with_scratch(buffer, &mut self.scratch[..needed]);
    }

    /// Cached `np.hanning(length)` with `energy = sum(w^2)`.
    pub fn hann_window(&mut self, length: usize) -> Arc<HannWindow> {
        if self.hann_windows.len() >= MAX_CACHED_WINDOW_LENGTHS && !self.hann_windows.contains_key(&length) {
            self.hann_windows.clear();
        }
        self.hann_windows
            .entry(length)
            .or_insert_with(|| {
                let weights = numpy_hanning(length);
                let energy = weights.iter().map(|weight| weight * weight).sum::<f64>();
                Arc::new(HannWindow { weights, energy })
            })
            .clone()
    }

    /// Cached window built by `build` for `length` (the correlation's Tukey taper).
    pub fn tukey_window(&mut self, length: usize, build: impl FnOnce(usize) -> Vec<f64>) -> Arc<[f64]> {
        if self.tukey_windows.len() >= MAX_CACHED_WINDOW_LENGTHS && !self.tukey_windows.contains_key(&length) {
            self.tukey_windows.clear();
        }
        self.tukey_windows
            .entry(length)
            .or_insert_with(|| Arc::from(build(length)))
            .clone()
    }

    /// `np.fft.rfft(signal, length)` (zero-padded or truncated to `length`).
    pub fn rfft(&mut self, signal: &[f64], length: usize) -> Vec<Complex64> {
        let mut buffer: Vec<Complex64> = (0..length)
            .map(|index| Complex64::new(signal.get(index).copied().unwrap_or(0.0), 0.0))
            .collect();
        let plan = self.forward(length);
        self.run(&plan, &mut buffer);
        buffer.truncate(length / 2 + 1);
        buffer
    }

    /// `np.fft.irfft(spectrum, length)` (backward normalisation).
    pub fn irfft(&mut self, spectrum: &[Complex64], length: usize) -> Vec<f64> {
        let half = length / 2;
        let mut buffer = vec![Complex64::new(0.0, 0.0); length];
        for bin in 0..=half {
            if let Some(value) = spectrum.get(bin) {
                buffer[bin] = *value;
            }
        }
        // c2r ignores the imaginary part of DC and (even length) Nyquist.
        buffer[0].im = 0.0;
        if length.is_multiple_of(2) {
            buffer[half].im = 0.0;
        }
        let upper = if length.is_multiple_of(2) { half } else { half + 1 };
        for bin in 1..upper {
            buffer[length - bin] = buffer[bin].conj();
        }
        let plan = self.inverse(length);
        self.run(&plan, &mut buffer);
        buffer
            .iter()
            .map(|value| value.re / length as f64)
            .collect()
    }

    /// `np.fft.ifft(full)` magnitudes (backward normalisation).
    pub fn ifft_magnitudes(&mut self, mut full: Vec<Complex64>) -> Vec<f64> {
        let length = full.len();
        let plan = self.inverse(length);
        self.run(&plan, &mut full);
        full.iter()
            .map(|value| (value / length as f64).norm())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_matches_numpy_linear_rule() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 20.0), 1.6);
        assert_eq!(median(&[3.0, 1.0, 2.0, 4.0]), 2.5);
    }

    #[test]
    fn interp_holds_edges_and_hits_knots() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [0.0, 10.0, 20.0];
        assert_eq!(interp(-1.0, &xp, &fp, 0.0, 0.0), 0.0);
        assert_eq!(interp(2.0, &xp, &fp, 0.0, 0.0), 20.0);
        assert_eq!(interp(0.5, &xp, &fp, 0.0, 0.0), 5.0);
        assert_eq!(interp_clamped(5.0, &xp, &fp), 20.0);
    }

    #[test]
    fn knot_lookup_matches_bisection_on_even_and_uneven_knots() {
        // Correlation lags as `frame_correlation` builds them (not exactly even in f64).
        let even: Vec<f64> = (0..=97).map(|index| (index as f64 / 4.0 - 12.0) / 12_000.0).collect();
        let uneven: Vec<f64> = (0..40).map(|index| (index as f64).powi(3) * 1e-3 - 0.5).collect();
        for knots in [&even, &uneven] {
            let (first, last) = (knots[0], knots[knots.len() - 1]);
            let mut queries: Vec<f64> = knots[..knots.len() - 1].to_vec();
            queries.extend(knots.windows(2).map(|pair| 0.5 * (pair[0] + pair[1])));
            queries.extend((0..1_000).map(|step| first + (last - first) * step as f64 / 1_000.0));
            queries.extend(knots[1..].iter().map(|knot| knot.next_down()));
            for x in queries.into_iter().filter(|x| *x >= first && *x < last) {
                assert_eq!(
                    last_knot_at_or_below(knots, x),
                    knots.partition_point(|knot| *knot <= x) - 1,
                    "x = {x:e}"
                );
            }
        }
    }

    #[test]
    fn selection_median_matches_sorted_median() {
        let mut state = 17u64;
        for count in 1..40 {
            let values: Vec<f64> = (0..count)
                .map(|_| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    // Repeats, signed zeros and ties on purpose.
                    [(state >> 40) as f64 / 1e3, 0.0, -0.0, 1.0][(state >> 20) as usize % 4]
                })
                .collect();
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            let expected = if count % 2 == 1 {
                sorted[count / 2]
            } else {
                (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0
            };
            assert_eq!(median(&values).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn irfft_inverts_rfft() {
        let mut transforms = SpectralTransforms::default();
        let signal = [1.0, -2.0, 0.5, 3.0, 0.0, 1.5];
        let spectrum = transforms.rfft(&signal, 8);
        let restored = transforms.irfft(&spectrum, 8);
        for (index, value) in signal.iter().enumerate() {
            assert!((restored[index] - value).abs() < 1e-12);
        }
    }

    #[test]
    fn arange_and_geomspace_match_numpy_lengths() {
        assert_eq!(arange(0.0, 360.0, 2.0).len(), 180);
        assert_eq!(arange(-30.0, 60.0 + 1e-12, 10.0).len(), 10);
        let rings = geomspace(1.0, 300.0, 40);
        assert_eq!(rings[0], 1.0);
        assert_eq!(rings[39], 300.0);
    }
}

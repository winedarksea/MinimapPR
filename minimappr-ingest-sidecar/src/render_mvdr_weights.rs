//! Per-bin MVDR math for `render_mvdr`: signed-frequency far-field steering,
//! trace-relative diagonal loading, and a Hermitian (Cholesky) solve.
//!
//! Everything here runs in f64: null depths of 30-60 dB need the loaded
//! covariance solve to stay accurate well past f32's ~1e-7 relative epsilon.

use std::f64::consts::PI;

use num_complex::Complex64;

/// Physical frequency of FFT bin `bin` for a real signal. Bins above N/2 are
/// the negative-frequency half; treating them as `bin * fs / N` (the old
/// behaviour) folds them onto `fs - f`, which is only phase-equivalent when
/// every mic delay is a whole number of samples.
pub(crate) fn signed_bin_frequency_hz(bin: usize, fft_size: usize, sample_rate_hz: f64) -> f64 {
    let bin_spacing_hz = sample_rate_hz / fft_size as f64;
    if bin <= fft_size / 2 {
        bin as f64 * bin_spacing_hz
    } else {
        (bin as f64 - fft_size as f64) * bin_spacing_hz
    }
}

/// Mic positions re-expressed relative to their centroid, plus that centroid.
/// Steering is referenced to the centroid so the beam output is time-aligned
/// to the array centre rather than to whichever mic sits at the frame origin.
pub(crate) fn centroid_relative_positions(
    mic_positions_m: &[[f32; 3]],
) -> (Vec<[f64; 3]>, [f64; 3]) {
    let count = mic_positions_m.len().max(1) as f64;
    let mut centroid = [0.0f64; 3];
    for position in mic_positions_m {
        for axis in 0..3 {
            centroid[axis] += position[axis] as f64 / count;
        }
    }
    let centered = mic_positions_m
        .iter()
        .map(|p| {
            [
                p[0] as f64 - centroid[0],
                p[1] as f64 - centroid[1],
                p[2] as f64 - centroid[2],
            ]
        })
        .collect();
    (centered, centroid)
}

/// Far-field steering vector d_m(f) = exp(-j 2 pi f tau_m) with
/// tau_m = -(p_m . u) / c: a plane wave from unit direction `u` reaches the
/// centroid-relative mic `p_m` tau_m seconds after the centroid. `frequency_hz`
/// must be signed (see `signed_bin_frequency_hz`).
pub(crate) fn far_field_steering_vector(
    direction_unit: [f64; 3],
    centered_mic_positions_m: &[[f64; 3]],
    frequency_hz: f64,
    speed_of_sound_mps: f64,
) -> Vec<Complex64> {
    centered_mic_positions_m
        .iter()
        .map(|p| {
            let arrival_delay_s =
                -(p[0] * direction_unit[0] + p[1] * direction_unit[1] + p[2] * direction_unit[2])
                    / speed_of_sound_mps;
            Complex64::from_polar(1.0, -2.0 * PI * frequency_hz * arrival_delay_s)
        })
        .collect()
}

/// Dense M x M complex matrix (row-major) used for spatial covariances.
#[derive(Clone, Debug)]
pub(crate) struct SpatialCovarianceMatrix {
    pub(crate) size: usize,
    pub(crate) entries: Vec<Complex64>,
}

impl SpatialCovarianceMatrix {
    pub(crate) fn zeros(size: usize) -> Self {
        Self {
            size,
            entries: vec![Complex64::new(0.0, 0.0); size * size],
        }
    }

    pub(crate) fn at(&self, row: usize, column: usize) -> Complex64 {
        self.entries[row * self.size + column]
    }

    /// entries += weight * x x^H
    pub(crate) fn accumulate_outer_product(&mut self, snapshot: &[Complex64], weight: f64) {
        for row in 0..self.size {
            for column in 0..self.size {
                self.entries[row * self.size + column] +=
                    snapshot[row] * snapshot[column].conj() * weight;
            }
        }
    }

    pub(crate) fn trace_real(&self) -> f64 {
        (0..self.size).map(|i| self.at(i, i).re).sum()
    }

    pub(crate) fn scaled(&self, factor: f64) -> Self {
        Self {
            size: self.size,
            entries: self.entries.iter().map(|value| value * factor).collect(),
        }
    }
}

/// Sliding-window covariance sum for one bin. Removing a frame subtracts its outer
/// product, which leaves floating-point residue (~eps x the earlier peak power, not
/// positive semi-definite) once only digitally silent frames remain, e.g. a zero-filled
/// gap after loud audio; the absolute loading floor cannot dominate that and Cholesky
/// then fails the whole render. Counting frames with energy lets an all-silent window
/// reset the sum to exactly zero (the floor then yields delay-and-sum, as intended).
#[derive(Clone, Debug)]
pub(crate) struct SlidingBinCovarianceSum {
    pub(crate) sum: SpatialCovarianceMatrix,
    frames_with_energy: usize,
}

impl SlidingBinCovarianceSum {
    pub(crate) fn zeros(size: usize) -> Self {
        Self { sum: SpatialCovarianceMatrix::zeros(size), frames_with_energy: 0 }
    }

    pub(crate) fn add_frame(&mut self, snapshot: &[Complex64]) {
        if snapshot.iter().any(|value| value.norm_sqr() > 0.0) {
            self.frames_with_energy += 1;
            self.sum.accumulate_outer_product(snapshot, 1.0);
        }
    }

    pub(crate) fn remove_frame(&mut self, snapshot: &[Complex64]) {
        if !snapshot.iter().any(|value| value.norm_sqr() > 0.0) {
            return;
        }
        self.frames_with_energy -= 1;
        if self.frames_with_energy == 0 {
            self.sum = SpatialCovarianceMatrix::zeros(self.sum.size);
        } else {
            self.sum.accumulate_outer_product(snapshot, -1.0);
        }
    }
}

/// Loaded covariance R + sigma I with sigma = max(trace_relative * tr(R) / M,
/// absolute_floor). Trace-relative loading keeps the regularisation strength
/// independent of signal level; the absolute floor only matters for
/// (near-)silent bins, where it turns MVDR into its infinite-loading limit
/// (delay-and-sum). Returns whether the floor set sigma.
pub(crate) fn diagonally_loaded_covariance(
    covariance: &SpatialCovarianceMatrix,
    trace_relative_loading: f64,
    absolute_loading_floor: f64,
) -> (SpatialCovarianceMatrix, bool) {
    let trace_scaled_loading =
        trace_relative_loading * covariance.trace_real() / covariance.size.max(1) as f64;
    let floor_applied = !(trace_scaled_loading >= absolute_loading_floor);
    let loading = if floor_applied {
        absolute_loading_floor
    } else {
        trace_scaled_loading
    };
    let mut loaded = covariance.clone();
    for i in 0..loaded.size {
        loaded.entries[i * loaded.size + i] += Complex64::new(loading, 0.0);
    }
    (loaded, floor_applied)
}

/// Solve A z = b for Hermitian positive-definite A via A = L L^H.
/// Returns None when A is not numerically positive definite.
pub(crate) fn hermitian_positive_definite_solve(
    matrix: &SpatialCovarianceMatrix,
    rhs: &[Complex64],
) -> Option<Vec<Complex64>> {
    let size = matrix.size;
    let mut lower = vec![Complex64::new(0.0, 0.0); size * size];
    for column in 0..size {
        let mut diagonal = matrix.at(column, column).re;
        for k in 0..column {
            diagonal -= lower[column * size + k].norm_sqr();
        }
        if !(diagonal > 0.0 && diagonal.is_finite()) {
            return None;
        }
        let pivot = diagonal.sqrt();
        lower[column * size + column] = Complex64::new(pivot, 0.0);
        for row in (column + 1)..size {
            let mut value = matrix.at(row, column);
            for k in 0..column {
                value -= lower[row * size + k] * lower[column * size + k].conj();
            }
            lower[row * size + column] = value / pivot;
        }
    }
    // Forward substitution: L y = b.
    let mut intermediate = vec![Complex64::new(0.0, 0.0); size];
    for row in 0..size {
        let mut value = rhs[row];
        for k in 0..row {
            value -= lower[row * size + k] * intermediate[k];
        }
        intermediate[row] = value / lower[row * size + row].re;
    }
    // Back substitution: L^H z = y.
    let mut solution = vec![Complex64::new(0.0, 0.0); size];
    for row in (0..size).rev() {
        let mut value = intermediate[row];
        for k in (row + 1)..size {
            value -= lower[k * size + row].conj() * solution[k];
        }
        solution[row] = value / lower[row * size + row].re;
    }
    Some(solution)
}

/// MVDR weights w = R^-1 d / (d^H R^-1 d) for an already-loaded covariance.
/// Apply as y = w^H x; then w^H d = 1 (distortionless toward `steering`).
pub(crate) fn mvdr_weights(
    loaded_covariance: &SpatialCovarianceMatrix,
    steering: &[Complex64],
) -> Option<Vec<Complex64>> {
    let inverse_times_steering = hermitian_positive_definite_solve(loaded_covariance, steering)?;
    let response_power: f64 = steering
        .iter()
        .zip(&inverse_times_steering)
        .map(|(d, z)| (d.conj() * z).re)
        .sum();
    if !(response_power > 0.0 && response_power.is_finite()) {
        return None;
    }
    Some(
        inverse_times_steering
            .into_iter()
            .map(|z| z / response_power)
            .collect(),
    )
}

/// Beam output w^H x for one bin.
pub(crate) fn apply_beam_weights(weights: &[Complex64], snapshot: &[Complex64]) -> Complex64 {
    weights
        .iter()
        .zip(snapshot)
        .map(|(w, x)| w.conj() * x)
        .sum()
}

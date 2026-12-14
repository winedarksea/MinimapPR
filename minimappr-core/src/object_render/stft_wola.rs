//! Block-streamed STFT analysis / weighted-overlap-add synthesis.
//!
//! Port of `minimappr/object_render/stft_block_processing.py`; the frame-grid
//! contract is identical so Rust and Python stems share one sample clock:
//! * the signal is virtually left-padded by `size - hop` samples, so frame `t`
//!   covers real samples `[t*hop - (size - hop), t*hop + hop)`;
//! * `size % hop == 0` and `size >= 2*hop`, so the sqrt-periodic-Hann pair sums
//!   to a flat envelope and analysis + synthesis reconstructs the input.
//!
//! Spectra blocks are flattened `[channel][frame][bin]`.

use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex64;
use rustfft::Fft;

use crate::fft_plan_cache::FftPlanCache;

use super::ObjectRenderError;

/// Envelope must be flat to this relative tolerance (Python's constant).
const ENVELOPE_FLATNESS_RELATIVE_TOLERANCE: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StftFrameGrid {
    pub stft_size: usize,
    pub stft_hop: usize,
    pub sample_count: usize,
}

impl StftFrameGrid {
    pub fn new(stft_size: usize, stft_hop: usize, sample_count: usize) -> Result<Self, ObjectRenderError> {
        if stft_size < 2 || stft_hop == 0 || stft_hop > stft_size {
            return Err(ObjectRenderError::InvalidInput(format!("invalid STFT size/hop {stft_size}/{stft_hop}")));
        }
        if !stft_size.is_multiple_of(stft_hop) {
            return Err(ObjectRenderError::InvalidInput(
                "stft_size must be a multiple of stft_hop for exact WOLA reconstruction".into(),
            ));
        }
        if stft_size / stft_hop < 2 {
            return Err(ObjectRenderError::InvalidInput(
                "sqrt-Hann WOLA needs at least 50% overlap (size >= 2*hop)".into(),
            ));
        }
        Ok(Self { stft_size, stft_hop, sample_count })
    }

    pub fn left_padding_samples(&self) -> usize {
        self.stft_size - self.stft_hop
    }

    pub fn frame_count(&self) -> usize {
        if self.sample_count == 0 {
            return 0;
        }
        (self.left_padding_samples() + self.sample_count - 1) / self.stft_hop + 1
    }

    pub fn bin_count(&self) -> usize {
        self.stft_size / 2 + 1
    }

    /// First real sample index (may be negative) frame `frame_index` covers.
    pub fn frame_start_sample(&self, frame_index: usize) -> i64 {
        (frame_index * self.stft_hop) as i64 - self.left_padding_samples() as i64
    }

    pub fn frame_center_sample(&self, frame_index: usize) -> f64 {
        self.frame_start_sample(frame_index) as f64 + self.stft_size as f64 / 2.0
    }

    /// `np.fft.rfftfreq(size, 1/fs)`.
    pub fn bin_frequencies_hz(&self, sample_rate_hz: f64) -> Vec<f64> {
        (0..self.bin_count()).map(|bin| bin as f64 * sample_rate_hz / self.stft_size as f64).collect()
    }

    /// `(first_frame, block_frame_count)` covering the grid (`iterate_frame_blocks`).
    pub fn frame_blocks(&self, frames_per_block: usize) -> Vec<(usize, usize)> {
        assert!(frames_per_block > 0, "frames_per_block must be > 0");
        (0..self.frame_count())
            .step_by(frames_per_block)
            .map(|first| (first, frames_per_block.min(self.frame_count() - first)))
            .collect()
    }
}

pub fn sqrt_periodic_hann_window(stft_size: usize) -> Vec<f64> {
    (0..stft_size)
        .map(|index| (0.5 - 0.5 * (2.0 * PI * index as f64 / stft_size as f64).cos()).sqrt())
        .collect()
}

/// Synthesis window divided by the (flat) overlap envelope.
pub fn wola_synthesis_window(grid: &StftFrameGrid) -> Result<Vec<f64>, ObjectRenderError> {
    let window = sqrt_periodic_hann_window(grid.stft_size);
    let mut envelope = vec![0.0f64; grid.stft_hop];
    for (index, value) in window.iter().enumerate() {
        envelope[index % grid.stft_hop] += value * value;
    }
    let maximum = envelope.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let minimum = envelope.iter().cloned().fold(f64::INFINITY, f64::min);
    let mean = envelope.iter().sum::<f64>() / envelope.len() as f64;
    if maximum - minimum > ENVELOPE_FLATNESS_RELATIVE_TOLERANCE * mean {
        return Err(ObjectRenderError::InvalidInput(
            "analysis/synthesis envelope is not flat for this size/hop".into(),
        ));
    }
    Ok(window.into_iter().map(|value| value / mean).collect())
}

/// Planned FFTs and windows for one grid.
pub struct WolaProcessor {
    pub grid: StftFrameGrid,
    analysis_window: Vec<f64>,
    synthesis_window: Vec<f64>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl WolaProcessor {
    pub fn new(grid: StftFrameGrid) -> Result<Self, ObjectRenderError> {
        Self::with_plan_cache(grid, &FftPlanCache::new())
    }

    /// As `new`, planning from a cache the caller keeps across grids.
    pub fn with_plan_cache(grid: StftFrameGrid, plans: &FftPlanCache<f64>) -> Result<Self, ObjectRenderError> {
        Ok(Self {
            analysis_window: sqrt_periodic_hann_window(grid.stft_size),
            synthesis_window: wola_synthesis_window(&grid)?,
            forward: plans.plan_forward(grid.stft_size),
            inverse: plans.plan_inverse(grid.stft_size),
            grid,
        })
    }

    /// STFT of frames `[first_frame, first_frame + block_frame_count)` of
    /// `signals` (one slice per channel): `[channel][frame][bin]`.
    pub fn analyse_frame_block<S: AsRef<[f32]>>(
        &self,
        signals: &[S],
        first_frame: usize,
        block_frame_count: usize,
    ) -> Vec<Complex64> {
        let size = self.grid.stft_size;
        let bins = self.grid.bin_count();
        let mut spectra = Vec::with_capacity(signals.len() * block_frame_count * bins);
        let mut buffer = vec![Complex64::new(0.0, 0.0); size];
        // `process` allocates its scratch on every call, i.e. per frame.
        let mut scratch = vec![Complex64::new(0.0, 0.0); self.forward.get_inplace_scratch_len()];
        for channel in signals {
            let channel = channel.as_ref();
            for frame_offset in 0..block_frame_count {
                let frame_start = self.grid.frame_start_sample(first_frame + frame_offset);
                for (index, slot) in buffer.iter_mut().enumerate() {
                    let sample_index = frame_start + index as i64;
                    let sample = if sample_index >= 0 && (sample_index as usize) < self.grid.sample_count {
                        channel[sample_index as usize] as f64
                    } else {
                        0.0
                    };
                    *slot = Complex64::new(sample * self.analysis_window[index], 0.0);
                }
                self.forward.process_with_scratch(&mut buffer, &mut scratch);
                spectra.extend_from_slice(&buffer[..bins]);
            }
        }
        spectra
    }

    /// Synthesise `spectra` (`channel_count` x frames x bins) and add (or
    /// subtract) into `output` (one f32 slice per channel). The block span is
    /// accumulated in f64 and cast once, matching the Python reference.
    pub fn overlap_add_frame_block(
        &self,
        spectra: &[Complex64],
        channel_count: usize,
        first_frame: usize,
        output: &mut [&mut [f32]],
        subtract: bool,
    ) {
        let size = self.grid.stft_size;
        let hop = self.grid.stft_hop;
        let bins = self.grid.bin_count();
        let block_frame_count = spectra.len() / (channel_count * bins);
        let span_length = (block_frame_count - 1) * hop + size;
        let span_start = self.grid.frame_start_sample(first_frame);
        let copy_start = span_start.max(0);
        let copy_end = (span_start + span_length as i64).min(self.grid.sample_count as i64);
        if copy_end <= copy_start {
            return;
        }
        let mut buffer = vec![Complex64::new(0.0, 0.0); size];
        let mut span = vec![0.0f64; span_length];
        let mut scratch = vec![Complex64::new(0.0, 0.0); self.inverse.get_inplace_scratch_len()];
        let normalisation = 1.0 / size as f64;
        for channel in 0..channel_count {
            span.iter_mut().for_each(|value| *value = 0.0);
            for frame_offset in 0..block_frame_count {
                let frame_spectrum = &spectra[(channel * block_frame_count + frame_offset) * bins..][..bins];
                fill_hermitian_spectrum(frame_spectrum, &mut buffer);
                self.inverse.process_with_scratch(&mut buffer, &mut scratch);
                let offset = frame_offset * hop;
                for index in 0..size {
                    span[offset + index] += buffer[index].re * normalisation * self.synthesis_window[index];
                }
            }
            let target = &mut output[channel];
            for sample_index in copy_start..copy_end {
                let contribution = span[(sample_index - span_start) as usize] as f32;
                if subtract {
                    target[sample_index as usize] -= contribution;
                } else {
                    target[sample_index as usize] += contribution;
                }
            }
        }
    }
}

/// Full-length spectrum for an inverse FFT of a real signal, as `np.fft.irfft`
/// builds it: DC and Nyquist imaginary parts are discarded.
fn fill_hermitian_spectrum(half_spectrum: &[Complex64], full: &mut [Complex64]) {
    let size = full.len();
    let bins = half_spectrum.len();
    full[..bins].copy_from_slice(half_spectrum);
    full[0].im = 0.0;
    if size.is_multiple_of(2) {
        full[size / 2].im = 0.0;
    }
    for bin in 1..size - bins + 1 {
        full[size - bin] = half_spectrum[bin].conj();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analysis_then_synthesis_reconstructs_the_signal() {
        let grid = StftFrameGrid::new(64, 16, 500).unwrap();
        let processor = WolaProcessor::new(grid).unwrap();
        let signal: Vec<f32> = (0..500).map(|index| ((index as f32) * 0.37).sin()).collect();
        let mut output = vec![0.0f32; 500];
        for (first, count) in grid.frame_blocks(7) {
            let spectra = processor.analyse_frame_block(&[&signal[..]], first, count);
            processor.overlap_add_frame_block(&spectra, 1, first, &mut [&mut output[..]], false);
        }
        for (expected, actual) in signal.iter().zip(&output) {
            assert!((expected - actual).abs() < 1e-5);
        }
    }
}

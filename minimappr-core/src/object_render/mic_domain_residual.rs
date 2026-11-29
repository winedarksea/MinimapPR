//! Microphone-domain residual `x_res = x - sum_k d_k * s_k`.
//!
//! Port of `minimappr/object_render/mic_domain_residual.py`: each delivered
//! (post-filtered, gated) stem is re-projected through its per-frame steering
//! on the extractor's STFT grid and subtracted, so bed + objects reproduce the
//! capture by construction.

use num_complex::Complex64;

use super::steering_vectors::ArraySteeringGeometry;
use super::stft_wola::WolaProcessor;
use super::ObjectRenderError;

pub struct StemReprojection<'a> {
    pub samples: &'a [f32],
    /// Centroid-relative source position per STFT frame.
    pub source_positions_per_frame: &'a [[f64; 3]],
}

pub fn microphone_domain_residual(
    microphone_signals: &[Vec<f32>],
    stems: &[StemReprojection<'_>],
    processor: &WolaProcessor,
    geometry: &ArraySteeringGeometry,
    frames_per_block: usize,
) -> Result<Vec<Vec<f32>>, ObjectRenderError> {
    let grid = processor.grid;
    let channels = geometry.channel_count();
    let bins = grid.bin_count();
    let mut residual: Vec<Vec<f32>> = microphone_signals.to_vec();
    for stem in stems {
        if stem.samples.len() != grid.sample_count || stem.source_positions_per_frame.len() != grid.frame_count() {
            return Err(ObjectRenderError::InvalidInput("stem length or per-frame positions do not match the grid".into()));
        }
        for (first_frame, block_frame_count) in grid.frame_blocks(frames_per_block) {
            let stem_spectra = processor.analyse_frame_block(&[stem.samples], first_frame, block_frame_count);
            if stem_spectra.iter().all(|value| *value == Complex64::new(0.0, 0.0)) {
                continue;
            }
            let mut microphone_spectra = vec![Complex64::new(0.0, 0.0); channels * block_frame_count * bins];
            let mut cached: Option<([f64; 3], Vec<Complex64>)> = None;
            for frame_offset in 0..block_frame_count {
                let position = stem.source_positions_per_frame[first_frame + frame_offset];
                if cached.as_ref().map(|(cached_position, _)| *cached_position != position).unwrap_or(true) {
                    cached = Some((position, geometry.steering(position)?));
                }
                let steering = &cached.as_ref().expect("cached above").1;
                for bin in 0..bins {
                    let source_bin = stem_spectra[frame_offset * bins + bin];
                    for channel in 0..channels {
                        microphone_spectra[(channel * block_frame_count + frame_offset) * bins + bin] =
                            steering[bin * channels + channel] * source_bin;
                    }
                }
            }
            let mut outputs: Vec<&mut [f32]> = residual.iter_mut().map(|channel| channel.as_mut_slice()).collect();
            processor.overlap_add_frame_block(&microphone_spectra, channels, first_frame, &mut outputs, true);
        }
    }
    Ok(residual)
}

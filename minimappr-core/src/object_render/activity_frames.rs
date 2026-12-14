//! Per-source activity on the STFT frame grid and the sample-domain gate.
//!
//! Activity spans arrive as half-open sample spans relative to the capture
//! start; the caller converts timestamps to samples. Each span is mapped onto
//! the STFT frames it touches, and the sample-domain gate (with fades) is
//! built from the same spans.

use std::f64::consts::PI;

use super::stft_wola::StftFrameGrid;

/// Frames whose support overlaps any half-open `[start, end)` sample span.
pub fn frames_overlapping_sample_spans(grid: &StftFrameGrid, sample_spans: &[[i64; 2]]) -> Vec<bool> {
    let frame_count = grid.frame_count();
    let mut mask = vec![false; frame_count];
    if frame_count == 0 {
        return mask;
    }
    let padding = grid.left_padding_samples() as i64;
    let hop = grid.stft_hop as i64;
    let size = grid.stft_size as i64;
    for &[span_start, span_end] in sample_spans {
        if span_end <= span_start {
            continue;
        }
        // Frame t covers [t*hop - pad, t*hop - pad + size): overlap iff it
        // starts before span_end and ends after span_start (floor division as in Python).
        let first_frame = (span_start + padding - size).div_euclid(hop) + 1;
        let last_frame = -((-(span_end + padding)).div_euclid(hop)) - 1;
        let first_frame = first_frame.max(0);
        let last_frame = last_frame.min(frame_count as i64 - 1);
        if last_frame >= first_frame {
            mask[first_frame as usize..=last_frame as usize].iter_mut().for_each(|value| *value = true);
        }
    }
    mask
}

/// Frame-domain activity of one source.
#[derive(Debug, Clone)]
pub struct SourceActivityFrames {
    pub sample_spans: Vec<[i64; 2]>,
    pub active: Vec<bool>,
    pub guarded_active: Vec<bool>,
}

impl SourceActivityFrames {
    pub fn new(grid: &StftFrameGrid, sample_spans: &[[i64; 2]], guard_samples: i64) -> Self {
        let guarded: Vec<[i64; 2]> =
            sample_spans.iter().map(|&[start, end]| [start - guard_samples, end + guard_samples]).collect();
        Self {
            sample_spans: sample_spans.to_vec(),
            active: frames_overlapping_sample_spans(grid, sample_spans),
            guarded_active: frames_overlapping_sample_spans(grid, &guarded),
        }
    }

    /// Frames usable for this source's noise covariance (outside guarded activity).
    pub fn silent_for_covariance(&self, frame: usize) -> bool {
        !self.guarded_active[frame]
    }
}

/// Gain in [0, 1] for samples `[first_sample, first_sample + sample_count)`:
/// unity inside each span, raised-cosine fade over `fade_samples` outside it.
pub fn activity_gate_for_samples(
    sample_spans: &[[i64; 2]],
    first_sample: i64,
    sample_count: usize,
    fade_samples: i64,
) -> Vec<f64> {
    let mut gate = vec![0.0f64; sample_count];
    for &[span_start, span_end] in sample_spans {
        if span_end <= span_start {
            continue;
        }
        // Only samples within the span plus its fade margins can be non-zero.
        let margin = fade_samples.max(0);
        let first_offset = (span_start - margin - first_sample).clamp(0, sample_count as i64) as usize;
        let end_offset = (span_end + margin - first_sample).clamp(0, sample_count as i64) as usize;
        for (offset, gain) in gate.iter_mut().enumerate().take(end_offset).skip(first_offset) {
            let sample_index = first_sample + offset as i64;
            if sample_index >= span_start && sample_index < span_end {
                *gain = 1.0;
                continue;
            }
            if fade_samples <= 0 {
                continue;
            }
            let distance = if sample_index < span_start { span_start - sample_index } else { sample_index - (span_end - 1) };
            if distance > 0 && distance <= fade_samples {
                let fade_gain = 0.5 + 0.5 * (PI * distance as f64 / (fade_samples + 1) as f64).cos();
                *gain = gain.max(fade_gain);
            }
        }
    }
    gate
}

//! Per-sensor ring buffer of audio on a shared nanosecond timeline.
//!
//! [`SensorStreamBuffer`] holds the most recent `max_duration_seconds` of one
//! channel. Each `append` places a block of samples by its packet start time
//! (nanoseconds) and, when the node provides them, its sample indices; lost
//! packets become zero-filled gaps tracked in a coverage mask, so a later
//! window can tell real audio from fill. Windows are read by end or centre time
//! (`window_ending_at`, `window_centered_at`), with optional concealment of
//! short gaps, plus coverage statistics for the same span.
//!
//! The sample-index <-> time mapping is one straight line
//! ([`crate::sample_timeline_mapping`]) that the timeline modules can re-anchor
//! or re-rate without moving any buffered sample. A large backward or forward
//! time jump re-anchors the buffer; stale frames older than the whole buffer are
//! dropped and counted. With the `tracing` feature, re-anchors are logged.
//!
//! Behaviour, including concealment, matches the reference Python
//! implementation in the MinimapPR repository.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::sample_timeline_mapping::SampleTimelineMapping;

const MAX_SPLINE_GAP_SAMPLES: usize = 15;
const MICRO_FADE_EDGE_SECONDS: f64 = 0.002;
/// Seconds of consecutive time-placed audio (no sample indices) older than the
/// whole buffer before it counts as a backward wall-clock step (re-anchor);
/// shorter runs are late stragglers, dropped while the buffered audio is kept.
/// A duration, so it means the same at every frame size. Mirrors Python
/// `DEFAULT_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS` (Settings
/// `localization_late_frame_reanchor_stale_seconds`).
pub const DEFAULT_LATE_FRAME_REANCHOR_STALE_SECONDS: f64 = 0.5;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioCoverageStats {
    pub sample_count: usize,
    pub covered_samples: usize,
    pub missing_samples: usize,
    pub coverage_ratio: f64,
    pub missing_ratio: f64,
    pub max_gap_samples: usize,
    pub max_gap_seconds: f64,
    pub warning: bool,
    pub degraded: bool,
}

#[derive(Clone, Debug)]
pub struct SensorStreamBuffer {
    sample_rate_hz: u32,
    max_samples: i64,
    timeline_origin_ns: Option<i128>,
    timeline_origin_sample_index: i64,
    /// Fitted crystal rate offset (4F); 0 = the nominal rate.
    timeline_rate_offset_ppb: i64,
    buffer_start_sample_index: i64,
    samples: VecDeque<f32>,
    coverage: VecDeque<bool>,
    /// Diagnostic counter: incremented when `append` resets the timeline anchor
    /// (NTP/GPS correction or a frame so far ahead/behind the buffer that
    /// allocating the in-between zero gap would be unbounded). Mirrors the
    /// Python `SensorStreamBuffer.reanchor_count` field one-for-one — both are
    /// surfaced via the cross-process status JSON so operators can correlate
    /// silent-pipeline-drop spikes to actual timeline drift.
    reanchor_count: u64,
    /// Frames older than the whole buffer span, dropped instead of wiping it.
    /// Mirrors Python `SensorStreamBuffer.late_frames_dropped_count`.
    late_frames_dropped_count: u64,
    late_frame_reanchor_stale_seconds: f64,
    consecutive_stale_time_placed_samples: u64,
}

impl SensorStreamBuffer {
    pub fn new(sample_rate_hz: u32, max_duration_seconds: f64) -> Self {
        let max_samples = (max_duration_seconds * f64::from(sample_rate_hz))
            .round()
            .max(1.0) as i64;
        Self {
            sample_rate_hz,
            max_samples,
            timeline_origin_ns: None,
            timeline_origin_sample_index: 0,
            timeline_rate_offset_ppb: 0,
            buffer_start_sample_index: 0,
            samples: VecDeque::new(),
            coverage: VecDeque::new(),
            reanchor_count: 0,
            late_frames_dropped_count: 0,
            late_frame_reanchor_stale_seconds: DEFAULT_LATE_FRAME_REANCHOR_STALE_SECONDS,
            consecutive_stale_time_placed_samples: 0,
        }
    }

    /// Overrides `DEFAULT_LATE_FRAME_REANCHOR_STALE_SECONDS`.
    pub fn with_late_frame_reanchor_stale_seconds(mut self, seconds: f64) -> Self {
        self.late_frame_reanchor_stale_seconds = seconds;
        self
    }

    pub fn reanchor_count(&self) -> u64 {
        self.reanchor_count
    }

    pub fn late_frames_dropped_count(&self) -> u64 {
        self.late_frames_dropped_count
    }

    // These accessors mirror the Python `MultiSensorBuffer.snapshot_state`
    // payload field-for-field. They're intentionally part of the public API
    // even though only tests / a future status surface call them today; the
    // parity contract is enforced by tests in dsp_worker_tests.rs.
    #[allow(dead_code)]
    pub fn sample_rate_hz_value(&self) -> u32 {
        self.sample_rate_hz
    }

    #[allow(dead_code)]
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// Wall-clock end of the buffered range, or None if the buffer is empty.
    #[allow(dead_code)]
    pub fn end_time_ns(&self) -> Option<i128> {
        if self.timeline_origin_ns.is_none() || self.samples.is_empty() {
            return None;
        }
        let end_sample = self.buffer_start_sample_index + self.samples.len() as i64;
        self.sample_index_to_time_ns(end_sample).ok()
    }

    /// Wall-clock start of the buffered range, or None if the buffer is empty.
    #[allow(dead_code)]
    pub fn start_time_ns(&self) -> Option<i128> {
        if self.timeline_origin_ns.is_none() || self.samples.is_empty() {
            return None;
        }
        self.sample_index_to_time_ns(self.buffer_start_sample_index)
            .ok()
    }

    fn sample_len(&self) -> usize {
        self.samples.len()
    }

    fn collect_samples_range(&self, start_offset: usize, end_offset: usize) -> Vec<f32> {
        copy_deque_range(&self.samples, start_offset, end_offset)
    }

    fn collect_coverage_range(&self, start_offset: usize, end_offset: usize) -> Vec<bool> {
        copy_deque_range(&self.coverage, start_offset, end_offset)
    }

    pub fn append(
        &mut self,
        start_time_ns: i128,
        samples: &[f32],
        start_sample_index: Option<i64>,
        end_sample_index: Option<i64>,
    ) -> Result<(), String> {
        let explicit_sample_coverage = start_sample_index.is_some();
        let incoming_start = start_sample_index.unwrap_or_else(|| {
            if self.timeline_origin_ns.is_none() {
                0
            } else {
                self.time_to_sample_index(start_time_ns).unwrap_or(0)
            }
        });
        let incoming_end = end_sample_index.unwrap_or(incoming_start + samples.len() as i64);
        if incoming_end < incoming_start {
            return Err("end_sample_index must be >= start_sample_index".to_string());
        }
        if (incoming_end - incoming_start) as usize != samples.len() {
            return Err("explicit sample coverage must match appended sample count".to_string());
        }

        if self.timeline_origin_ns.is_none() {
            self.reset(start_time_ns, incoming_start, samples);
            return Ok(());
        }
        if samples.is_empty() {
            return Ok(());
        }

        let current_start = self.buffer_start_sample_index;
        let current_end = current_start + self.sample_len() as i64;
        let mut incoming_start = incoming_start;

        if explicit_sample_coverage {
            let expected_start_time_ns = self.sample_index_to_time_ns(incoming_start)?;
            let timestamp_correction_ns = (start_time_ns - expected_start_time_ns).abs();
            let reset_threshold_ns =
                self.max_samples as i128 * 1_000_000_000_i128 / i128::from(self.sample_rate_hz);
            if timestamp_correction_ns > reset_threshold_ns {
                self.reanchor_count = self.reanchor_count.saturating_add(1);
                #[cfg(feature = "tracing")]
                tracing::warn!(
                    sample_rate_hz = self.sample_rate_hz,
                    timestamp_correction_ns = %timestamp_correction_ns,
                    reset_threshold_ns = %reset_threshold_ns,
                    new_start_time_ns = %start_time_ns,
                    reanchor_count = self.reanchor_count,
                    "SensorStreamBuffer re-anchor (timestamp correction)",
                );
                self.reset(start_time_ns, incoming_start, samples);
                return Ok(());
            }
        }

        // A frame older than the whole buffer span is a late straggler (e.g. a
        // store-forward replay): drop it, never the live audio. Index-placed
        // frames reach here only with a timestamp that agrees with their index
        // (a clock correction re-anchored above), so they are always late.
        // Time-placed ones may instead be a backward wall-clock step, which
        // shows as every following frame being stale: re-anchor after a run.
        let frame_is_older_than_buffer = incoming_start < current_start - self.max_samples;
        if frame_is_older_than_buffer {
            if explicit_sample_coverage {
                self.late_frames_dropped_count = self.late_frames_dropped_count.saturating_add(1);
                return Ok(());
            }
            self.consecutive_stale_time_placed_samples = self
                .consecutive_stale_time_placed_samples
                .saturating_add(samples.len() as u64);
            let stale_seconds =
                self.consecutive_stale_time_placed_samples as f64 / f64::from(self.sample_rate_hz);
            if stale_seconds < self.late_frame_reanchor_stale_seconds {
                self.late_frames_dropped_count = self.late_frames_dropped_count.saturating_add(1);
                return Ok(());
            }
        }
        self.consecutive_stale_time_placed_samples = 0;

        if incoming_start > current_end + self.max_samples || frame_is_older_than_buffer {
            self.reanchor_count = self.reanchor_count.saturating_add(1);
            #[cfg(feature = "tracing")]
            tracing::warn!(
                sample_rate_hz = self.sample_rate_hz,
                incoming_start_sample_index = incoming_start,
                current_start_sample_index = current_start,
                current_end_sample_index = current_end,
                max_samples = self.max_samples,
                new_start_time_ns = %start_time_ns,
                reanchor_count = self.reanchor_count,
                "SensorStreamBuffer re-anchor (out-of-bounds frame)",
            );
            self.reset(start_time_ns, incoming_start, samples);
            return Ok(());
        }

        if !explicit_sample_coverage {
            let drift = incoming_start - current_end;
            let snap_tolerance = (samples.len() as i64 / 2).max(1);
            if -snap_tolerance < drift && drift < snap_tolerance {
                incoming_start = current_end;
            }
        }

        let incoming_end = incoming_start + samples.len() as i64;

        // Fast path: append after current tail, zero-filling any missing span while
        // keeping coverage false so canonical buffered audio reflects real loss.
        if incoming_start >= current_end {
            let gap = (incoming_start - current_end) as usize;
            if gap > 0 {
                self.samples.resize(self.sample_len() + gap, 0.0_f32);
                self.coverage.resize(self.coverage.len() + gap, false);
            }
            self.samples.extend(samples.iter().copied());
            self.coverage
                .resize(self.coverage.len() + samples.len(), true);
            self.prune();
            return Ok(());
        }

        // Fast path: incoming frame is fully inside current buffer bounds.
        if incoming_start >= current_start && incoming_end <= current_end {
            let offset = (incoming_start - current_start) as usize;
            for (index, sample) in samples.iter().copied().enumerate() {
                self.samples[offset + index] = sample;
                self.coverage[offset + index] = true;
            }
            return Ok(());
        }

        // Fast path: overlap tail then extend past current end.
        if incoming_start >= current_start
            && incoming_start < current_end
            && incoming_end > current_end
        {
            let offset = (incoming_start - current_start) as usize;
            let overlap_len = (current_end - incoming_start) as usize;
            for (index, sample) in samples.iter().take(overlap_len).copied().enumerate() {
                self.samples[offset + index] = sample;
                self.coverage[offset + index] = true;
            }
            self.samples.extend(samples[overlap_len..].iter().copied());
            self.coverage.resize(
                self.coverage.len() + samples.len().saturating_sub(overlap_len),
                true,
            );
            self.prune();
            return Ok(());
        }

        // Fallback path for prepend and complex overlap patterns.
        let merged_start = current_start.min(incoming_start);
        let merged_end = current_end.max(incoming_end);
        let mut merged = vec![0.0_f32; (merged_end - merged_start) as usize];
        let mut merged_coverage = vec![false; (merged_end - merged_start) as usize];

        let existing_offset = (current_start - merged_start) as usize;
        for (index, sample) in self.samples.iter().copied().enumerate() {
            merged[existing_offset + index] = sample;
        }
        for (index, covered) in self.coverage.iter().copied().enumerate() {
            merged_coverage[existing_offset + index] = covered;
        }

        let incoming_offset = (incoming_start - merged_start) as usize;
        merged[incoming_offset..incoming_offset + samples.len()].copy_from_slice(samples);
        merged_coverage[incoming_offset..incoming_offset + samples.len()].fill(true);

        self.samples = VecDeque::from(merged);
        self.coverage = VecDeque::from(merged_coverage);
        self.buffer_start_sample_index = merged_start;
        self.prune();
        Ok(())
    }

    pub fn window_ending_at(&self, end_time_ns: i128, window_seconds: f64) -> Option<Vec<f32>> {
        let window_samples = (window_seconds * f64::from(self.sample_rate_hz))
            .round()
            .max(1.0) as i64;
        let end_sample = self.time_to_sample_index(end_time_ns).ok()?;
        let start_sample = end_sample - window_samples;
        let end_offset = end_sample - self.buffer_start_sample_index;
        // Clamp the start to the beginning of the buffer so partial windows (e.g.
        // when the buffer has less than classification_window_seconds of history)
        // return whatever audio IS available rather than None.  Returning None here
        // caused every sensor to fall back to the 80 ms localization window, which
        // is far too short for BirdNET and produced only "unknown" (0.0) classifications.
        // We still return None when the end is beyond what has been buffered because
        // that would require future samples.
        if end_offset <= 0 || end_offset > self.sample_len() as i64 {
            return None;
        }
        let start_offset = (start_sample - self.buffer_start_sample_index).max(0) as usize;
        if start_offset >= end_offset as usize {
            return None;
        }
        Some(self.collect_samples_range(start_offset, end_offset as usize))
    }

    /// Extract a trailing render window while applying gap concealment only to the
    /// returned copy. The canonical buffer remains zero-filled so localization and
    /// classifier inputs still reflect real missing coverage.
    pub fn window_ending_at_with_gap_concealment(
        &self,
        end_time_ns: i128,
        window_seconds: f64,
    ) -> Option<Vec<f32>> {
        let window_samples = (window_seconds * f64::from(self.sample_rate_hz))
            .round()
            .max(1.0) as i64;
        let end_sample = self.time_to_sample_index(end_time_ns).ok()?;
        let start_sample = end_sample - window_samples;
        let end_offset = end_sample - self.buffer_start_sample_index;
        if end_offset <= 0 || end_offset > self.sample_len() as i64 {
            return None;
        }
        let start_offset = (start_sample - self.buffer_start_sample_index).max(0) as usize;
        if start_offset >= end_offset as usize {
            return None;
        }
        let mut window = self.collect_samples_range(start_offset, end_offset as usize);
        let window_coverage = self.collect_coverage_range(start_offset, end_offset as usize);
        conceal_missing_spans_in_window(&mut window, &window_coverage, self.sample_rate_hz);
        Some(window)
    }

    /// Extract a window centered on `center_time_ns`, matching Python's `get_window`.
    /// Used for localization where TDOA is computed relative to the window center.
    pub fn window_centered_at(
        &self,
        center_time_ns: i128,
        window_seconds: f64,
    ) -> Option<Vec<f32>> {
        let window_samples = (window_seconds * f64::from(self.sample_rate_hz))
            .round()
            .max(1.0) as i64;
        let center_sample = self.time_to_sample_index(center_time_ns).ok()?;
        let start_sample = center_sample - (window_samples / 2);
        let end_sample = start_sample + window_samples;
        let start_offset = start_sample - self.buffer_start_sample_index;
        let end_offset = end_sample - self.buffer_start_sample_index;
        if start_offset < 0 || end_offset > self.sample_len() as i64 {
            return None;
        }
        Some(self.collect_samples_range(start_offset as usize, end_offset as usize))
    }

    /// Coverage stats for a window centered on `center_time_ns`.
    pub fn coverage_centered_at(
        &self,
        center_time_ns: i128,
        window_seconds: f64,
    ) -> Option<AudioCoverageStats> {
        let window_coverage = self.coverage_mask_centered_at(center_time_ns, window_seconds)?;
        Some(coverage_stats(&window_coverage, self.sample_rate_hz))
    }

    /// Per-sample coverage (true = received audio, false = zero fill) of the
    /// window `window_centered_at` returns, sample for sample. The solve's
    /// joint-coverage pair rule needs where the gaps are, not only how many.
    pub fn coverage_mask_centered_at(
        &self,
        center_time_ns: i128,
        window_seconds: f64,
    ) -> Option<Vec<bool>> {
        let window_samples = (window_seconds * f64::from(self.sample_rate_hz))
            .round()
            .max(1.0) as i64;
        let center_sample = self.time_to_sample_index(center_time_ns).ok()?;
        let start_sample = center_sample - (window_samples / 2);
        let end_sample = start_sample + window_samples;
        let start_offset = start_sample - self.buffer_start_sample_index;
        let end_offset = end_sample - self.buffer_start_sample_index;
        if start_offset < 0 || end_offset > self.coverage.len() as i64 {
            return None;
        }
        Some(self.collect_coverage_range(start_offset as usize, end_offset as usize))
    }

    pub fn coverage_ending_at(
        &self,
        end_time_ns: i128,
        window_seconds: f64,
    ) -> Option<AudioCoverageStats> {
        let window_samples = (window_seconds * f64::from(self.sample_rate_hz))
            .round()
            .max(1.0) as i64;
        let end_sample = self.time_to_sample_index(end_time_ns).ok()?;
        let start_sample = end_sample - window_samples;
        let end_offset = end_sample - self.buffer_start_sample_index;
        if end_offset <= 0 || end_offset > self.coverage.len() as i64 {
            return None;
        }
        let start_offset = (start_sample - self.buffer_start_sample_index).max(0) as usize;
        if start_offset >= end_offset as usize {
            return None;
        }
        let window_coverage = self.collect_coverage_range(start_offset, end_offset as usize);
        Some(coverage_stats(&window_coverage, self.sample_rate_hz))
    }

    fn reset(&mut self, start_time_ns: i128, start_sample_index: i64, samples: &[f32]) {
        self.timeline_origin_ns = Some(start_time_ns);
        self.timeline_origin_sample_index = start_sample_index;
        self.buffer_start_sample_index = start_sample_index;
        self.samples = VecDeque::from(samples.to_vec());
        self.coverage = VecDeque::from(vec![true; samples.len()]);
        self.prune();
    }

    fn prune(&mut self) {
        if self.sample_len() as i64 <= self.max_samples {
            return;
        }
        // Drop exactly the minimum number of samples needed to fit within max_samples.
        // Draining a VecDeque front range moves no memory — aggressive
        // chunked dropping is not needed and would create coverage gaps in the
        // 30-second BirdNET classification window.
        let drop = (self.sample_len() as i64 - self.max_samples).max(0) as usize;
        self.samples.drain(..drop);
        self.coverage.drain(..drop.min(self.coverage.len()));
        self.buffer_start_sample_index += drop as i64;
    }

    /// The line every sample is timed by (`sample_timeline_mapping.rs`); at a
    /// zero rate offset it is exactly the pre-4F nominal-rate arithmetic.
    pub fn timeline_mapping(&self) -> Option<SampleTimelineMapping> {
        Some(SampleTimelineMapping {
            origin_time_ns: self.timeline_origin_ns?,
            origin_sample_index: self.timeline_origin_sample_index,
            sample_rate_hz: self.sample_rate_hz,
            rate_offset_ppb: self.timeline_rate_offset_ppb,
        })
    }

    pub fn timeline_rate_offset_ppb(&self) -> i64 {
        self.timeline_rate_offset_ppb
    }

    fn time_to_sample_index(&self, time_ns: i128) -> Result<i64, String> {
        self.timeline_mapping()
            .map(|mapping| mapping.sample_index_at_time_ns(time_ns))
            .ok_or_else(|| "timeline origin is not initialized".to_string())
    }

    fn sample_index_to_time_ns(&self, sample_index: i64) -> Result<i128, String> {
        self.timeline_mapping()
            .map(|mapping| mapping.time_at_sample_index_ns(sample_index))
            .ok_or_else(|| "timeline origin is not initialized".to_string())
    }

    pub fn time_for_sample_index(&self, sample_index: i64) -> Option<i128> {
        self.sample_index_to_time_ns(sample_index).ok()
    }

    /// Replaces the timeline with a fitted one (`timeline_rate_fit.rs`): new
    /// origin and rate, same samples and coverage, so buffered audio is
    /// retimed in place like a slew. The rate survives a later full reset (it
    /// is the crystal's, not the anchor's). A no-op before the first append
    /// or for a mapping at another sample rate. Mirrors Python
    /// `SensorStreamBuffer.apply_timeline_mapping`.
    pub fn apply_timeline_mapping(&mut self, mapping: SampleTimelineMapping) {
        if self.timeline_origin_ns.is_none() || mapping.sample_rate_hz != self.sample_rate_hz {
            return;
        }
        self.timeline_origin_ns = Some(mapping.origin_time_ns);
        self.timeline_origin_sample_index = mapping.origin_sample_index;
        self.timeline_rate_offset_ppb = mapping.rate_offset_ppb;
    }

    /// Moves the timeline origin by `shift_ns` (a step re-anchor or drift
    /// slew, `timeline_discipline.rs`). Samples and coverage stay where they
    /// are in sample-index space, so nothing is dropped or zero-filled; every
    /// buffered sample is retimed by the same amount. Mirrors Python
    /// `SensorStreamBuffer.shift_timeline_origin`. A no-op before the first
    /// append. Not a `reanchor_count` event: that counter means audio was cleared.
    pub fn shift_timeline_origin(&mut self, shift_ns: i128) {
        if let Some(origin_ns) = self.timeline_origin_ns.as_mut() {
            *origin_ns += shift_ns;
        }
    }
}

/// `deque[start..end]` (end clamped to the length) as at most two slice
/// copies, one per ring half, instead of an element-by-element iterator walk.
fn copy_deque_range<T: Copy>(deque: &VecDeque<T>, start: usize, end: usize) -> Vec<T> {
    let end = end.min(deque.len());
    if start >= end {
        return Vec::new();
    }
    let (front, back) = deque.as_slices();
    let mut copied = Vec::with_capacity(end - start);
    if start < front.len() {
        copied.extend_from_slice(&front[start..end.min(front.len())]);
    }
    if end > front.len() {
        copied.extend_from_slice(&back[start.saturating_sub(front.len())..end - front.len()]);
    }
    copied
}

pub fn coverage_stats(coverage: &[bool], sample_rate_hz: u32) -> AudioCoverageStats {
    let sample_count = coverage.len();
    if sample_count == 0 {
        return AudioCoverageStats {
            sample_count: 0,
            covered_samples: 0,
            missing_samples: 0,
            coverage_ratio: 0.0,
            missing_ratio: 1.0,
            max_gap_samples: 0,
            max_gap_seconds: 0.0,
            warning: true,
            degraded: true,
        };
    }
    let mut missing_samples = 0;
    let mut max_gap_samples = 0;
    let mut current_gap = 0;
    for covered in coverage {
        if *covered {
            current_gap = 0;
        } else {
            missing_samples += 1;
            current_gap += 1;
            max_gap_samples = max_gap_samples.max(current_gap);
        }
    }
    let covered_samples = sample_count - missing_samples;
    let max_gap_seconds = max_gap_samples as f64 / f64::from(sample_rate_hz);
    let missing_ratio = missing_samples as f64 / sample_count as f64;
    AudioCoverageStats {
        sample_count,
        covered_samples,
        missing_samples,
        coverage_ratio: covered_samples as f64 / sample_count as f64,
        missing_ratio,
        max_gap_samples,
        max_gap_seconds,
        warning: missing_ratio > 0.01 || max_gap_seconds > 0.100,
        degraded: missing_ratio > 0.05 || max_gap_seconds > 0.250,
    }
}

fn conceal_missing_spans_in_window(samples: &mut [f32], coverage: &[bool], sample_rate_hz: u32) {
    if samples.len() != coverage.len() {
        return;
    }
    let mut active_gap_start = None;
    for (sample_index, covered) in coverage.iter().copied().enumerate() {
        match (active_gap_start, covered) {
            (None, false) => active_gap_start = Some(sample_index),
            (Some(gap_start), true) => {
                conceal_gap_in_samples(
                    samples,
                    gap_start,
                    sample_index - gap_start,
                    sample_rate_hz,
                );
                active_gap_start = None;
            }
            _ => {}
        }
    }
}

fn conceal_gap_in_samples(
    samples: &mut [f32],
    gap_start_offset: usize,
    gap_len: usize,
    sample_rate_hz: u32,
) {
    if gap_len == 0 {
        return;
    }
    let gap_end_offset = gap_start_offset + gap_len;
    if gap_start_offset == 0 || gap_end_offset >= samples.len() {
        return;
    }

    let left_anchor = samples[gap_start_offset - 1];
    let right_anchor = samples[gap_end_offset];
    let concealed_gap = if gap_len <= MAX_SPLINE_GAP_SAMPLES {
        let left_context = if gap_start_offset >= 2 {
            samples[gap_start_offset - 2]
        } else {
            left_anchor
        };
        let right_context = if gap_end_offset + 1 < samples.len() {
            samples[gap_end_offset + 1]
        } else {
            right_anchor
        };
        synthesize_catmull_rom_gap(
            left_context,
            left_anchor,
            right_anchor,
            right_context,
            gap_len,
        )
    } else {
        synthesize_micro_fade_gap(left_anchor, right_anchor, gap_len, sample_rate_hz)
    };

    samples[gap_start_offset..gap_end_offset].copy_from_slice(&concealed_gap);
}

fn synthesize_catmull_rom_gap(p0: f32, p1: f32, p2: f32, p3: f32, gap_len: usize) -> Vec<f32> {
    let lower_bound = p0.min(p1).min(p2).min(p3);
    let upper_bound = p0.max(p1).max(p2).max(p3);
    (0..gap_len)
        .map(|offset| {
            let t = (offset + 1) as f32 / (gap_len + 1) as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let interpolated = 0.5_f32
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            interpolated.clamp(lower_bound, upper_bound)
        })
        .collect()
}

fn synthesize_micro_fade_gap(
    left_anchor: f32,
    right_anchor: f32,
    gap_len: usize,
    sample_rate_hz: u32,
) -> Vec<f32> {
    let desired_edge_samples = (MICRO_FADE_EDGE_SECONDS * f64::from(sample_rate_hz))
        .round()
        .max(1.0) as usize;
    let edge_samples = desired_edge_samples.min(gap_len / 2).max(1);
    let fade_denominator = edge_samples.saturating_sub(1).max(1) as f32;
    let mut concealed = vec![0.0_f32; gap_len];

    for (offset, sample) in concealed.iter_mut().enumerate().take(edge_samples) {
        let phase = if edge_samples == 1 {
            0.5_f32
        } else {
            offset as f32 / fade_denominator
        };
        let angle = phase.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
        *sample = left_anchor * angle.cos().powi(2);
    }

    let fade_in_start = gap_len.saturating_sub(edge_samples);
    for offset in 0..edge_samples {
        let phase = if edge_samples == 1 {
            0.5_f32
        } else {
            offset as f32 / fade_denominator
        };
        let angle = phase.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
        concealed[fade_in_start + offset] = right_anchor * angle.sin().powi(2);
    }

    concealed
}

#[cfg(test)]
#[path = "sensor_stream_buffer_concealment_parity_tests.rs"]
mod concealment_parity_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deque_range_copy_matches_iterator_walk_across_the_ring_seam() {
        let mut deque: VecDeque<i32> = VecDeque::with_capacity(16);
        deque.extend(0..12);
        deque.drain(..9);
        deque.extend(12..22); // wraps: front and back halves both populated
        assert!(!deque.as_slices().1.is_empty());
        for start in 0..=deque.len() + 1 {
            for end in 0..=deque.len() + 2 {
                let expected: Vec<i32> = deque
                    .iter()
                    .skip(start)
                    .take(end.saturating_sub(start))
                    .copied()
                    .collect();
                assert_eq!(copy_deque_range(&deque, start, end), expected, "{start}..{end}");
            }
        }
    }

    #[test]
    fn overlap_merge_overwrites_existing_samples() {
        let sr = 16_000;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        buffer
            .append(t0, &[1.0, 1.0, 1.0, 1.0], Some(0), Some(4))
            .unwrap();
        buffer
            .append(
                t0 + (2 * 1_000_000_000_i128 / i128::from(sr)),
                &[9.0, 9.0, 9.0, 9.0],
                Some(2),
                Some(6),
            )
            .unwrap();

        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 1.0, 9.0, 9.0, 9.0, 9.0]
        );
        assert_eq!(
            buffer.coverage.iter().copied().collect::<Vec<_>>(),
            vec![true, true, true, true, true, true]
        );
    }

    #[test]
    fn late_frame_replaces_zero_gap() {
        let sr = 16_000;
        let chunk_ns = 4 * 1_000_000_000_i128 / i128::from(sr);
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        buffer.append(t0, &[1.0; 4], None, None).unwrap();
        buffer
            .append(t0 + (2 * chunk_ns), &[3.0; 4], None, None)
            .unwrap();
        buffer.append(t0 + chunk_ns, &[2.0; 4], None, None).unwrap();
        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
        );
        assert_eq!(
            buffer
                .coverage_ending_at(
                    t0 + (12 * 1_000_000_000_i128 / i128::from(sr)),
                    12.0 / f64::from(sr)
                )
                .unwrap()
                .coverage_ratio,
            1.0
        );
    }

    #[test]
    fn explicit_sample_index_gaps_mark_missing_coverage() {
        let sr = 16_000;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        buffer
            .append(t0, &[1.0, 1.0, 1.0, 1.0], Some(0), Some(4))
            .unwrap();
        buffer
            .append(
                t0 + (8 * 1_000_000_000_i128 / i128::from(sr)),
                &[2.0, 2.0, 2.0, 2.0],
                Some(8),
                Some(12),
            )
            .unwrap();

        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]
        );
        let stats = buffer
            .coverage_ending_at(
                t0 + (12 * 1_000_000_000_i128 / i128::from(sr)),
                12.0 / f64::from(sr),
            )
            .unwrap();
        assert_eq!(stats.covered_samples, 8);
        assert_eq!(stats.missing_samples, 4);
        assert_eq!(stats.max_gap_samples, 4);
        assert!(stats.warning);
        assert!(stats.degraded);
    }

    #[test]
    fn explicit_contiguous_samples_reanchor_after_large_timestamp_correction() {
        let sr = 16_000;
        let frame_samples = 1_024;
        let stale_start_ns = 1_000_000_000_000_000_000_i128;
        let corrected_start_ns = stale_start_ns + 600_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 30.0);
        buffer
            .append(
                stale_start_ns,
                &vec![1.0; frame_samples],
                Some(0),
                Some(frame_samples as i64),
            )
            .unwrap();
        buffer
            .append(
                corrected_start_ns,
                &vec![2.0; frame_samples],
                Some(frame_samples as i64),
                Some((frame_samples * 2) as i64),
            )
            .unwrap();

        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![2.0; frame_samples]
        );
        assert_eq!(buffer.timeline_origin_ns, Some(corrected_start_ns));
        assert_eq!(buffer.timeline_origin_sample_index, frame_samples as i64);
        assert_eq!(buffer.buffer_start_sample_index, frame_samples as i64);
        assert_eq!(
            buffer.coverage.iter().copied().collect::<Vec<_>>(),
            vec![true; frame_samples]
        );
    }

    /// Diagnostic-counter regression: the two reset paths in `append` are the
    /// Rust mirror of Python's `SensorStreamBuffer.reanchor_count`. The Python
    /// pipeline incident that motivated this work would have been diagnosed
    /// faster if this counter had existed; assert it climbs deterministically.
    #[test]
    fn reanchor_count_increments_on_each_reset_path() {
        let sr = 16_000;
        let frame_samples = 1_024;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        let t0 = 1_000_000_000_000_000_000_i128;

        // Initial append establishes the timeline — NOT a re-anchor.
        buffer
            .append(t0, &vec![1.0; frame_samples], None, None)
            .unwrap();
        assert_eq!(buffer.reanchor_count(), 0);

        // Trip the out-of-bounds reset path with a 1-hour forward jump.
        let one_hour_ns = 3_600_i128 * 1_000_000_000_i128;
        buffer
            .append(t0 + one_hour_ns, &vec![2.0; frame_samples], None, None)
            .unwrap();
        assert_eq!(buffer.reanchor_count(), 1);

        // Trip the explicit-coverage timestamp-correction path. Provide a
        // sample-contiguous index but a wall-time that differs by more than
        // the buffer's max_duration_seconds.
        let next_index = (frame_samples * 2) as i64;
        let corrected_t = t0 + one_hour_ns + 600_000_000_000_i128;
        buffer
            .append(
                corrected_t,
                &vec![3.0; frame_samples],
                Some(next_index),
                Some(next_index + frame_samples as i64),
            )
            .unwrap();
        assert_eq!(buffer.reanchor_count(), 2);
    }

    /// Parity with Python `test_late_frame_older_than_buffer_is_dropped_not_reanchored`.
    #[test]
    fn late_frame_older_than_buffer_is_dropped_not_reanchored() {
        let sr = 16_000;
        let frame_samples = 1_024_usize;
        let mut buffer = SensorStreamBuffer::new(sr, 1.0);
        let t0 = 1_000_000_000_000_000_000_i128;
        let frame_ns = frame_samples as i128 * 1_000_000_000 / i128::from(sr);
        let late_start_index = -(3 * sr as i64);
        buffer
            .append(
                t0,
                &vec![1.0; frame_samples],
                Some(0),
                Some(frame_samples as i64),
            )
            .unwrap();

        // Index-placed straggler from 3 s earlier: dropped, buffer kept.
        buffer
            .append(
                t0 - 3_000_000_000,
                &vec![9.0; frame_samples],
                Some(late_start_index),
                Some(late_start_index + frame_samples as i64),
            )
            .unwrap();
        assert_eq!(buffer.reanchor_count(), 0);
        assert_eq!(buffer.late_frames_dropped_count(), 1);
        assert_eq!(buffer.sample_count(), frame_samples);

        // Time-placed: stale audio short of the configured duration is dropped;
        // the frame that reaches it is a clock step and re-anchors. Same
        // duration at two frame sizes -> different frame counts.
        for (frame_samples, expected_frames_to_reanchor) in [(1_024_usize, 8_u64), (320, 25)] {
            assert_eq!(
                stale_time_placed_frames_until_reanchor(sr, frame_samples, t0),
                expected_frames_to_reanchor
            );
        }
        let mut short_threshold =
            SensorStreamBuffer::new(sr, 1.0).with_late_frame_reanchor_stale_seconds(0.1);
        short_threshold
            .append(t0, &vec![1.0; 1_024], None, None)
            .unwrap();
        short_threshold
            .append(t0 - 3_600_i128 * 1_000_000_000, &vec![2.0; 1_024], None, None)
            .unwrap();
        short_threshold
            .append(
                t0 - 3_600_i128 * 1_000_000_000 + frame_ns,
                &vec![2.0; 1_024],
                None,
                None,
            )
            .unwrap();
        assert_eq!(short_threshold.reanchor_count(), 1);
    }

    /// Frames (1-based) of a backward-stepped time-placed run until the re-anchor.
    fn stale_time_placed_frames_until_reanchor(sr: u32, frame_samples: usize, t0: i128) -> u64 {
        let frame_ns = frame_samples as i128 * 1_000_000_000 / i128::from(sr);
        let mut buffer = SensorStreamBuffer::new(sr, 1.0);
        buffer.append(t0, &vec![1.0; frame_samples], None, None).unwrap();
        let stepped_back_t0 = t0 - 3_600_i128 * 1_000_000_000;
        for frame in 0..1_000_u64 {
            buffer
                .append(
                    stepped_back_t0 + i128::from(frame) * frame_ns,
                    &vec![2.0; frame_samples],
                    None,
                    None,
                )
                .unwrap();
            if buffer.reanchor_count() == 1 {
                assert_eq!(buffer.late_frames_dropped_count(), frame);
                return frame + 1;
            }
        }
        panic!("never re-anchored");
    }

    /// A step re-anchor or drift slew retimes the buffer without touching
    /// its audio: same samples, same coverage, no reset counted.
    #[test]
    fn shifting_the_timeline_origin_retimes_without_dropping_audio() {
        let sr = 16_000;
        let frame_samples = 512;
        let shift_ns = 21_000_000_i128;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        buffer.shift_timeline_origin(shift_ns);
        assert_eq!(
            buffer.start_time_ns(),
            None,
            "no-op before the first append"
        );
        for frame in 0..4_i64 {
            let start = frame * frame_samples;
            buffer
                .append(
                    t0 + i128::from(frame) * 32_000_000,
                    &vec![frame as f32; frame_samples as usize],
                    Some(start),
                    Some(start + frame_samples),
                )
                .unwrap();
        }
        let samples_before: Vec<f32> = buffer.samples.iter().copied().collect();
        buffer.shift_timeline_origin(shift_ns);
        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            samples_before
        );
        assert!(buffer.coverage.iter().all(|covered| *covered));
        assert_eq!(buffer.start_time_ns(), Some(t0 + shift_ns));
        assert_eq!(
            buffer.time_for_sample_index(frame_samples),
            Some(t0 + 32_000_000 + shift_ns)
        );
        assert_eq!(buffer.reanchor_count(), 0);
        // The next frame on the corrected clock lands contiguously.
        let next = 4 * frame_samples;
        buffer
            .append(
                t0 + 4 * 32_000_000 + shift_ns,
                &vec![9.0; frame_samples as usize],
                Some(next),
                Some(next + frame_samples),
            )
            .unwrap();
        assert_eq!(buffer.sample_count(), 5 * frame_samples as usize);
        assert!(buffer.coverage.iter().all(|covered| *covered));
    }

    #[test]
    fn trailing_window_returns_partial_audio() {
        let sr = 16_000;
        let mut buffer = SensorStreamBuffer::new(sr, 40.0);
        let samples = vec![1.0_f32; 3 * sr as usize];
        let t0 = 1_000_000_000_000_000_000_i128;
        buffer.append(t0, &samples, None, None).unwrap();
        let window = buffer.window_ending_at(t0 + 3_000_000_000, 30.0).unwrap();
        assert_eq!(window.len(), samples.len());
    }

    // --- Phase 1a: cross-language buffer parity ---

    /// Two non-overlapping frames with an explicit gap preserve false coverage bits
    /// and keep the canonical buffer zero-filled.
    #[test]
    fn multi_frame_merge_with_gap_zero_fills_and_preserves_coverage() {
        let sr = 16_000;
        let t0 = 1_000_000_000_000_000_000_i128;
        let ns_per_sample = 1_000_000_000_i128 / i128::from(sr);
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);

        // Frame A: samples 0–3 with value 1.0
        buffer.append(t0, &[1.0; 4], Some(0), Some(4)).unwrap();
        // Frame B: samples 8–11 with value 2.0 (gap of 4 samples)
        buffer
            .append(t0 + 8 * ns_per_sample, &[2.0; 4], Some(8), Some(12))
            .unwrap();

        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]
        );
        // Gap in the middle must have false coverage.
        let expected_coverage = vec![
            true, true, true, true, false, false, false, false, true, true, true, true,
        ];
        assert_eq!(
            buffer.coverage.iter().copied().collect::<Vec<_>>(),
            expected_coverage
        );
    }

    #[test]
    fn concealed_trailing_window_uses_cosine_micro_fades_without_mutating_buffer() {
        let sr = 16_000;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);

        buffer.append(t0, &[0.75_f32; 8], Some(0), Some(8)).unwrap();
        buffer
            .append(
                t0 + (72 * 1_000_000_000_i128 / i128::from(sr)),
                &[0.25_f32; 8],
                Some(72),
                Some(80),
            )
            .unwrap();

        let concealed_window = buffer
            .window_ending_at_with_gap_concealment(
                t0 + (80 * 1_000_000_000_i128 / i128::from(sr)),
                80.0 / f64::from(sr),
            )
            .unwrap();
        let gap = &concealed_window[8..72];
        assert_eq!(gap.first().copied(), Some(0.75_f32));
        assert_eq!(gap.last().copied(), Some(0.25_f32));
        assert!(gap.iter().any(|sample| sample.abs() < 1.0e-6));
        assert_eq!(
            buffer
                .samples
                .iter()
                .skip(8)
                .take(64)
                .copied()
                .collect::<Vec<_>>(),
            vec![0.0_f32; 64]
        );
        assert_eq!(
            buffer
                .coverage
                .iter()
                .skip(8)
                .take(64)
                .filter(|covered| !**covered)
                .count(),
            64
        );
    }

    #[test]
    fn concealed_trailing_window_smooths_tiny_gap_without_mutating_buffer() {
        let sr = 16_000;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);

        buffer.append(t0, &[1.0_f32; 4], Some(0), Some(4)).unwrap();
        buffer
            .append(
                t0 + (8 * 1_000_000_000_i128 / i128::from(sr)),
                &[2.0_f32; 4],
                Some(8),
                Some(12),
            )
            .unwrap();

        let concealed_window = buffer
            .window_ending_at_with_gap_concealment(
                t0 + (12 * 1_000_000_000_i128 / i128::from(sr)),
                12.0 / f64::from(sr),
            )
            .unwrap();
        assert_eq!(&concealed_window[..4], &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(&concealed_window[8..], &[2.0, 2.0, 2.0, 2.0]);
        assert!(concealed_window[4..8]
            .iter()
            .all(|sample| *sample > 1.0 && *sample < 2.0));
        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]
        );
    }

    /// A single continuous frame produces full coverage with no gaps.
    #[test]
    fn zero_fill_semantics_continuous_frame_gives_full_coverage() {
        let sr = 16_000;
        let t0 = 2_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 2.0);

        buffer
            .append(t0, &[0.5_f32; 512], Some(0), Some(512))
            .unwrap();

        let stats = buffer
            .coverage_ending_at(
                t0 + 512 * 1_000_000_000_i128 / i128::from(sr),
                512.0 / f64::from(sr),
            )
            .unwrap();

        assert_eq!(stats.missing_samples, 0);
        assert_eq!(stats.coverage_ratio, 1.0);
        assert!(!stats.warning);
        assert!(!stats.degraded);
    }

    /// Coverage stats at the warning/degraded thresholds match the documented
    /// boundaries (>1% missing → warning, >5% missing → degraded).
    #[test]
    fn coverage_stats_warning_and_degraded_thresholds() {
        let sr = 16_000_u32;
        // 1.5% missing → warning only (not degraded)
        let mut cov = vec![true; 1000];
        cov[100..115].fill(false); // 15 / 1000 = 1.5%
        let stats = coverage_stats(&cov, sr);
        assert!(stats.warning, "1.5% missing should be warning");
        assert!(!stats.degraded, "1.5% missing should not be degraded");

        // 6% missing → both warning and degraded
        let mut cov2 = vec![true; 1000];
        cov2[0..60].fill(false); // 60 / 1000 = 6%
        let stats2 = coverage_stats(&cov2, sr);
        assert!(stats2.warning);
        assert!(stats2.degraded, "6% missing should be degraded");

        // max_gap_seconds > 0.100 also triggers warning (120ms = 1920 samples)
        let gap_samples = (0.120 * f64::from(sr)) as usize; // 1920
        let mut cov3 = vec![true; gap_samples + 500]; // ensure slice is large enough
        cov3[0..gap_samples].fill(false);
        let stats3 = coverage_stats(&cov3, sr);
        assert!(stats3.warning, "120ms gap should trigger warning");
        assert_eq!(stats3.max_gap_samples, gap_samples);
    }

    /// Appending a frame whose timestamp disagrees with its explicit sample index
    /// by more than max_duration causes a buffer reset, discarding stale data.
    #[test]
    fn sample_rate_reset_discards_stale_data_on_clock_correction() {
        let sr = 16_000_u32;
        let t0 = 1_000_000_000_000_000_000_i128;
        // Buffer capacity = 1 second worth.
        let mut buffer = SensorStreamBuffer::new(sr, 1.0);

        // First frame: sample index 0, timestamp t0.
        buffer
            .append(t0, &[1.0_f32; 128], Some(0), Some(128))
            .unwrap();
        assert_eq!(buffer.samples.len(), 128);

        // Second frame: same sample indices but timestamp shifted by >1 s.
        // This exceeds the reset threshold, so the buffer should reset.
        let corrected_t0 = t0 + 2_000_000_000_i128; // +2 s
        buffer
            .append(corrected_t0, &[2.0_f32; 128], Some(0), Some(128))
            .unwrap();

        // After reset, only the new frame should be in the buffer.
        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            vec![2.0_f32; 128]
        );
        assert_eq!(buffer.timeline_origin_ns, Some(corrected_t0));
    }

    /// The implicit-index snap tolerance correctly joins back-to-back frames
    /// without creating false gaps.
    #[test]
    fn snap_tolerance_joins_consecutive_frames_without_gap() {
        let sr = 16_000_u32;
        let ns_per_chunk = 512 * 1_000_000_000_i128 / i128::from(sr);
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);

        // Send 4 consecutive 512-sample frames without explicit sample indices.
        for i in 0..4_i128 {
            buffer
                .append(
                    t0 + i * ns_per_chunk,
                    &[f32::from(i as i16 + 1); 512],
                    None,
                    None,
                )
                .unwrap();
        }

        // Should have exactly 4 × 512 samples with 100% coverage.
        assert_eq!(buffer.samples.len(), 4 * 512);
        let end_ns = t0 + 4 * ns_per_chunk;
        let stats = buffer
            .coverage_ending_at(end_ns, 4.0 * 512.0 / f64::from(sr))
            .unwrap();
        assert_eq!(stats.missing_samples, 0);
        assert_eq!(stats.coverage_ratio, 1.0);
    }

    #[test]
    fn coverage_window_before_buffer_start_returns_none() {
        let sr = 16_000_u32;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        buffer
            .append(t0, &[1.0_f32; 2_048], Some(0), Some(2_048))
            .unwrap();

        let early_end_time_ns = t0 - 1_000_000_000_i128;
        assert!(
            buffer.coverage_ending_at(early_end_time_ns, 0.5).is_none(),
            "coverage window ending before buffer start should return None"
        );
    }

    #[test]
    fn audio_window_before_buffer_start_returns_none() {
        let sr = 16_000_u32;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        buffer
            .append(t0, &[1.0_f32; 2_048], Some(0), Some(2_048))
            .unwrap();

        let early_end_time_ns = t0 - 1_000_000_000_i128;
        assert!(
            buffer.window_ending_at(early_end_time_ns, 0.5).is_none(),
            "audio window ending before buffer start should return None"
        );
    }

    #[test]
    fn prune_drops_exact_overflow_to_preserve_coverage_continuity() {
        let sr = 16_u32;
        let t0 = 1_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 1.0);

        buffer
            .append(t0, &[1.0_f32; 16], Some(0), Some(16))
            .unwrap();
        buffer
            .append(
                t0 + (16 * 1_000_000_000_i128 / i128::from(sr)),
                &[2.0_f32; 1],
                Some(16),
                Some(17),
            )
            .unwrap();

        // max_samples=16, overflow=1: exactly 1 sample should be dropped.
        // Aggressive chunked dropping would create false coverage gaps in the
        // BirdNET classification window, so prune must be exact.
        assert_eq!(buffer.buffer_start_sample_index, 1);
        assert_eq!(buffer.samples.len(), 16);
        assert_eq!(buffer.samples[0], 1.0);
        assert_eq!(buffer.samples.back().copied(), Some(2.0));
    }

    /// A fitted timeline retimes in place, keeps every sample, survives a
    /// full reset as a rate, and maps later frames contiguously.
    #[test]
    fn applying_a_fitted_timeline_retimes_without_dropping_audio() {
        let sr = 16_000_u32;
        let frame_samples = 512_i64;
        let t0 = 1_000_000_000_000_000_000_i128;
        let mut buffer = SensorStreamBuffer::new(sr, 5.0);
        let fitted = SampleTimelineMapping {
            origin_time_ns: t0 + 64_000_500,
            origin_sample_index: 2 * frame_samples,
            sample_rate_hz: sr,
            rate_offset_ppb: 20_000,
        };
        buffer.apply_timeline_mapping(fitted);
        assert_eq!(
            buffer.timeline_mapping(),
            None,
            "no-op before the first append"
        );
        for frame in 0..4_i64 {
            let start = frame * frame_samples;
            buffer
                .append(
                    t0 + i128::from(frame) * 32_000_000,
                    &vec![frame as f32; frame_samples as usize],
                    Some(start),
                    Some(start + frame_samples),
                )
                .unwrap();
        }
        let samples_before: Vec<f32> = buffer.samples.iter().copied().collect();
        buffer.apply_timeline_mapping(SampleTimelineMapping {
            sample_rate_hz: 48_000,
            ..fitted
        });
        assert_eq!(
            buffer.timeline_rate_offset_ppb(),
            0,
            "another rate is refused"
        );
        buffer.apply_timeline_mapping(fitted);
        assert_eq!(
            buffer.samples.iter().copied().collect::<Vec<_>>(),
            samples_before
        );
        assert_eq!(buffer.timeline_mapping(), Some(fitted));
        assert_eq!(
            buffer.time_for_sample_index(2 * frame_samples),
            Some(t0 + 64_000_500)
        );
        // 32 ms of samples last 32 ms + 640 ns at +20 ppm.
        assert_eq!(
            buffer.time_for_sample_index(3 * frame_samples),
            Some(t0 + 96_001_140)
        );
        assert_eq!(
            buffer.time_to_sample_index(t0 + 96_001_140),
            Ok(3 * frame_samples)
        );
        assert_eq!(buffer.reanchor_count(), 0);
        // A full reset re-anchors the origin but keeps the crystal's rate.
        buffer
            .append(
                t0 + 3_600_000_000_000,
                &vec![1.0; 512],
                Some(4 * frame_samples),
                None,
            )
            .unwrap();
        assert_eq!(buffer.reanchor_count(), 1);
        assert_eq!(buffer.timeline_rate_offset_ppb(), 20_000);
    }
}

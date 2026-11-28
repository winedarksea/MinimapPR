//! Sustained narrowband detector (plan package 2B): long-integration
//! detection of a faint narrowband call (coyote howl, FM tone 3-6 dB over the
//! in-band floor) that no frame-level RMS gate opens on.
//!
//! Why it works where a broadband trigger cannot: the call barely moves a
//! full-band frame RMS, but in its own narrow band it stands well clear of
//! the floor for seconds. The detector runs the Stage 1 band analyzer and
//! gated noise floor (`crate::stage1`) at the node's sample rate
//! (`Stage1Configuration::at_sample_rate`) and integrates narrowband contrast:
//!
//! - contrast per frame = strongest band's excess over its floor minus the
//!   larger of the median band's excess and its flank bands' mean excess
//!   (never below 0), capped: a broadband burst (raindrop) lifting every band,
//!   or a smooth tilted thump (wind, footsteps) lifting the low bands
//!   together, scores ~0, and one loud click cannot open alone;
//! - evidence = one-sided CUSUM of `(contrast - reference) * hop`: it drains
//!   in noise and accumulates while a call stays above the reference;
//! - open at `open_evidence_db_seconds` after `minimum_call_seconds_to_open`;
//!   close after `close_release_seconds` below `call_contrast_db`, or when
//!   the call reaches `max_open_seconds` (the family's `max_solve_span_seconds`).
//!
//! The closed event carries the call span (first to last call-level frame),
//! which `dsp_sustained_narrowband_family.rs` turns into an
//! open-to-close solve span. Sans-IO. Mirrored by
//! `minimappr/core/sustained_narrowband_detector.py`; parity via the sidecar
//! `detector-family-oracle` (`sustained_narrowband_detector` case kind).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::stage1::band_analyzer::{SubBandEnergyAnalyzer, SubBandLayout};
use crate::stage1::noise_floor::{energy_ratio_db, GatedNoiseFloorTracker, NoiseFloorSmoothing};
use crate::stage1::{Stage1Configuration, Stage1DetectionMode};

/// The rate the `*_at_base_rate` sample counts are stated at.
pub const SUSTAINED_NARROWBAND_BASE_SAMPLE_RATE_HZ: u32 = 48_000;

/// Tunables (defaults: see the Python mirror's field comments, which explain
/// each value; the parity test asserts both defaults are equal).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SustainedNarrowbandDetectorConfiguration {
    /// 20 ms hop, 85 ms window at 48 kHz: ~12 Hz bins concentrate a tone.
    pub hop_samples_at_base_rate: usize,
    pub analysis_window_samples_at_base_rate: usize,
    /// 200 Hz-4 kHz: howl fundamentals and low harmonics, most FM tones.
    pub band_count: usize,
    pub lowest_band_edge_hz: f64,
    pub highest_band_edge_hz: f64,
    pub minimum_band_width_bins: usize,
    /// 100 ms band-energy averaging against chi-square flicker.
    pub band_energy_smoothing_frames: usize,
    pub noise_floor_warmup_frames: u64,
    pub noise_floor_warmup_smoothing: f64,
    pub noise_floor_tracking_smoothing: f64,
    /// Near-frozen rise above the gate: a call does not lift its own floor.
    pub noise_floor_rise_while_active_smoothing: f64,
    pub noise_floor_fall_smoothing: f64,
    pub noise_floor_update_gate_db: f64,
    /// Bands next to the peak skipped by the flank reference (a vibrato
    /// tone spreads into its neighbour), then how many bands each side form it.
    pub flank_guard_bands: usize,
    pub flank_width_bands: usize,
    pub frame_contrast_ceiling_db: f64,
    /// CUSUM drift: noise contrast (max-over-bands flicker) drains evidence.
    pub evidence_reference_contrast_db: f64,
    pub open_evidence_db_seconds: f64,
    pub minimum_call_seconds_to_open: f64,
    /// A frame at or above this is part of the call: it starts the span,
    /// extends it and holds it open (well above noise flicker).
    pub call_contrast_db: f64,
    pub close_release_seconds: f64,
    pub max_open_seconds: f64,
}

impl Default for SustainedNarrowbandDetectorConfiguration {
    fn default() -> Self {
        Self {
            hop_samples_at_base_rate: 960,
            analysis_window_samples_at_base_rate: 4096,
            band_count: 48,
            lowest_band_edge_hz: 200.0,
            highest_band_edge_hz: 4_000.0,
            minimum_band_width_bins: 3,
            band_energy_smoothing_frames: 5,
            noise_floor_warmup_frames: 50,
            noise_floor_warmup_smoothing: 0.1,
            noise_floor_tracking_smoothing: 0.01,
            noise_floor_rise_while_active_smoothing: 0.0005,
            noise_floor_fall_smoothing: 0.05,
            noise_floor_update_gate_db: 3.0,
            flank_guard_bands: 1,
            flank_width_bands: 3,
            frame_contrast_ceiling_db: 15.0,
            evidence_reference_contrast_db: 3.0,
            open_evidence_db_seconds: 3.0,
            minimum_call_seconds_to_open: 0.5,
            call_contrast_db: 5.0,
            close_release_seconds: 0.3,
            max_open_seconds: 4.0,
        }
    }
}

impl SustainedNarrowbandDetectorConfiguration {
    /// The Stage 1 band analyzer / floor configuration at `sample_rate_hz`.
    pub fn stage1_configuration(&self, sample_rate_hz: u32) -> Result<Stage1Configuration, String> {
        let base = Stage1Configuration {
            input_sample_rate_hz: SUSTAINED_NARROWBAND_BASE_SAMPLE_RATE_HZ,
            hop_length_samples: self.hop_samples_at_base_rate,
            analysis_window_samples: self.analysis_window_samples_at_base_rate,
            band_count: self.band_count,
            history_lowest_band_edge_hz: self.lowest_band_edge_hz,
            history_highest_band_edge_hz: self.highest_band_edge_hz,
            minimum_band_width_bins: self.minimum_band_width_bins,
            trigger_band_low_hz: self.lowest_band_edge_hz,
            trigger_band_high_hz: self.highest_band_edge_hz,
            noise_floor_warmup_frames: self.noise_floor_warmup_frames,
            noise_floor_warmup_smoothing: self.noise_floor_warmup_smoothing,
            noise_floor_tracking_smoothing: self.noise_floor_tracking_smoothing,
            noise_floor_rise_while_active_smoothing: self.noise_floor_rise_while_active_smoothing,
            noise_floor_fall_smoothing: self.noise_floor_fall_smoothing,
            noise_floor_update_gate_db: self.noise_floor_update_gate_db,
            ..Stage1Configuration::for_mode(Stage1DetectionMode::Drone)
        };
        base.at_sample_rate(sample_rate_hz)
    }
}

/// Mean excess of the bands `guard + 1 ..= guard + width` away from the peak
/// on either side (those that exist); `-inf` when there are none.
fn flank_mean_excess_db(
    excess_db: &[f64],
    peak_band_index: usize,
    configuration: &SustainedNarrowbandDetectorConfiguration,
) -> f64 {
    let nearest_offset = configuration.flank_guard_bands + 1;
    let farthest_offset = configuration.flank_guard_bands + configuration.flank_width_bands;
    let flank: Vec<f64> = (nearest_offset..=farthest_offset)
        .flat_map(|offset| [peak_band_index.checked_sub(offset), Some(peak_band_index + offset)])
        .flatten()
        .filter_map(|band_index| excess_db.get(band_index).copied())
        .collect();
    if flank.is_empty() {
        return f64::NEG_INFINITY;
    }
    flank.iter().sum::<f64>() / flank.len() as f64
}

/// At least one frame; rounded half away from zero (the mirror does the same).
fn frames_for_seconds(seconds: f64, hop_seconds: f64) -> usize {
    ((seconds / hop_seconds).round() as usize).max(1)
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SustainedNarrowbandEvent {
    Opened {
        frame_index: u64,
        decision_sample_index: u64,
        call_start_sample_index: u64,
        contrast_db: f64,
        evidence_db_seconds: f64,
    },
    Closed {
        frame_index: u64,
        decision_sample_index: u64,
        call_start_sample_index: u64,
        /// End of the last call-level frame (the cap frame when capped).
        call_end_sample_index: u64,
        band_low_hz: f64,
        band_high_hz: f64,
        peak_contrast_db: f64,
        reached_max_open_seconds: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SustainedNarrowbandFrameDiagnostics {
    pub frame_index: u64,
    pub frame_end_sample_index: u64,
    pub contrast_db: f64,
    pub evidence_db_seconds: f64,
    pub peak_band_index: usize,
}

/// The call the evidence is accumulating for (from its first call-level frame).
#[derive(Clone, Copy, Debug)]
struct CallCandidate {
    start_frame_index: u64,
    start_sample_index: u64,
    band_low_index: usize,
    band_high_index: usize,
    peak_contrast_db: f64,
}

/// One node's detector at one sample rate.
pub struct SustainedNarrowbandDetector {
    configuration: SustainedNarrowbandDetectorConfiguration,
    stage1: Stage1Configuration,
    analyzer: SubBandEnergyAnalyzer,
    floor: GatedNoiseFloorTracker,
    hop_seconds: f64,
    minimum_call_frames: u64,
    close_release_frames: usize,
    analysis_buffers: Vec<VecDeque<f32>>,
    next_expected_sample_index: Option<u64>,
    samples_since_last_frame: usize,
    recent_band_energies: VecDeque<Vec<f64>>,
    frame_index: u64,
    evidence_db_seconds: f64,
    candidate: Option<CallCandidate>,
    is_open: bool,
    frames_below_close: usize,
    last_active_end_sample_index: u64,
    stream_discontinuities: u64,
    frame_diagnostics: Option<Vec<SustainedNarrowbandFrameDiagnostics>>,
    scratch_frame: Vec<f32>,
    scratch_band_energies: Vec<f64>,
}

impl SustainedNarrowbandDetector {
    pub fn new(
        configuration: SustainedNarrowbandDetectorConfiguration,
        sample_rate_hz: u32,
    ) -> Result<Self, String> {
        let stage1 = configuration.stage1_configuration(sample_rate_hz)?;
        let hop_seconds = stage1.hop_length_samples as f64 / f64::from(sample_rate_hz);
        Ok(Self {
            analyzer: SubBandEnergyAnalyzer::new(&stage1),
            floor: GatedNoiseFloorTracker::new(
                stage1.band_count,
                NoiseFloorSmoothing::from_configuration(&stage1),
            ),
            hop_seconds,
            minimum_call_frames: frames_for_seconds(
                configuration.minimum_call_seconds_to_open,
                hop_seconds,
            ) as u64,
            close_release_frames: frames_for_seconds(configuration.close_release_seconds, hop_seconds),
            analysis_buffers: Vec::new(),
            next_expected_sample_index: None,
            samples_since_last_frame: 0,
            recent_band_energies: VecDeque::new(),
            frame_index: 0,
            evidence_db_seconds: 0.0,
            candidate: None,
            is_open: false,
            frames_below_close: 0,
            last_active_end_sample_index: 0,
            stream_discontinuities: 0,
            frame_diagnostics: None,
            scratch_frame: Vec::with_capacity(stage1.analysis_window_samples),
            scratch_band_energies: Vec::with_capacity(stage1.band_count),
            configuration,
            stage1,
        })
    }

    pub fn stage1_configuration(&self) -> &Stage1Configuration {
        &self.stage1
    }

    pub fn band_layouts(&self) -> &[SubBandLayout] {
        self.analyzer.band_layouts()
    }

    pub fn is_open(&self) -> bool {
        self.is_open
    }

    /// The open call's start (device sample index), while open.
    pub fn open_call_start_sample_index(&self) -> Option<u64> {
        self.candidate
            .filter(|_| self.is_open)
            .map(|candidate| candidate.start_sample_index)
    }

    pub fn stream_discontinuities(&self) -> u64 {
        self.stream_discontinuities
    }

    /// Starts recording per-frame diagnostics (oracle / tuning only).
    pub fn record_frame_diagnostics(&mut self) {
        self.frame_diagnostics = Some(Vec::new());
    }

    pub fn frame_diagnostics(&self) -> &[SustainedNarrowbandFrameDiagnostics] {
        self.frame_diagnostics.as_deref().unwrap_or(&[])
    }

    /// Feed equal-length channels (full scale 1.0) starting at device sample
    /// `first_sample_index`. A gap or overlap restarts the analysis window
    /// and the energy smoothing (the floor and any open call persist).
    pub fn process_block<C: AsRef<[f32]>>(
        &mut self,
        first_sample_index: u64,
        channels: &[C],
    ) -> Vec<SustainedNarrowbandEvent> {
        let mut events = Vec::new();
        let sample_count = channels.iter().map(|channel| channel.as_ref().len()).min().unwrap_or(0);
        if channels.is_empty() || sample_count == 0 {
            return events;
        }
        match self.next_expected_sample_index {
            Some(expected) if expected != first_sample_index => {
                self.stream_discontinuities += 1;
                self.analysis_buffers.clear();
                self.samples_since_last_frame = 0;
                self.recent_band_energies.clear();
            }
            _ => {}
        }
        if self.analysis_buffers.len() != channels.len() {
            self.analysis_buffers = vec![
                VecDeque::with_capacity(self.stage1.analysis_window_samples);
                channels.len()
            ];
            self.samples_since_last_frame = 0;
        }
        let window = self.stage1.analysis_window_samples;
        let mut next_sample_index = first_sample_index;
        for sample_offset in 0..sample_count {
            for (buffer, channel) in self.analysis_buffers.iter_mut().zip(channels) {
                if buffer.len() == window {
                    buffer.pop_front();
                }
                buffer.push_back(channel.as_ref()[sample_offset]);
            }
            next_sample_index += 1;
            self.samples_since_last_frame += 1;
            if self.samples_since_last_frame >= self.stage1.hop_length_samples
                && self.analysis_buffers[0].len() == window
            {
                self.samples_since_last_frame = 0;
                self.analyze_frame(next_sample_index, &mut events);
            }
        }
        self.next_expected_sample_index = Some(next_sample_index);
        events
    }

    fn analyze_frame(&mut self, frame_end_sample_index: u64, events: &mut Vec<SustainedNarrowbandEvent>) {
        let mut mean_band_energies = vec![0.0; self.stage1.band_count];
        for buffer in &self.analysis_buffers {
            self.scratch_frame.clear();
            self.scratch_frame.extend(buffer.iter().copied());
            self.analyzer
                .band_energies(&self.scratch_frame, &mut self.scratch_band_energies);
            for (mean, energy) in mean_band_energies.iter_mut().zip(&self.scratch_band_energies) {
                *mean += energy;
            }
        }
        let channel_count = self.analysis_buffers.len() as f64;
        mean_band_energies.iter_mut().for_each(|mean| *mean /= channel_count);
        let smoothing_frames = self.configuration.band_energy_smoothing_frames.max(1);
        if self.recent_band_energies.len() == smoothing_frames {
            self.recent_band_energies.pop_front();
        }
        self.recent_band_energies.push_back(mean_band_energies);
        let retained = self.recent_band_energies.len() as f64;
        let smoothed: Vec<f64> = (0..self.stage1.band_count)
            .map(|band_index| {
                self.recent_band_energies
                    .iter()
                    .map(|row| row[band_index])
                    .sum::<f64>()
                    / retained
            })
            .collect();
        if self.floor.frames_observed() >= self.stage1.noise_floor_warmup_frames {
            self.evaluate(&smoothed, frame_end_sample_index, events);
        }
        // The floor tracks band energies only; the broadband floor is unused here.
        self.floor.update(&smoothed, 0.0);
        self.frame_index += 1;
    }

    fn evaluate(
        &mut self,
        smoothed: &[f64],
        frame_end_sample_index: u64,
        events: &mut Vec<SustainedNarrowbandEvent>,
    ) {
        let configuration = &self.configuration;
        let excess_db: Vec<f64> = smoothed
            .iter()
            .zip(self.floor.band_floor_energies())
            .map(|(&energy, &floor)| energy_ratio_db(energy, floor))
            .collect();
        // First maximum on ties, as numpy's argmax.
        let (peak_band_index, peak_excess_db) = excess_db.iter().copied().enumerate().fold(
            (0, f64::NEG_INFINITY),
            |best, (index, excess)| if excess > best.1 { (index, excess) } else { best },
        );
        let mut sorted_excess_db = excess_db.clone();
        sorted_excess_db.sort_by(f64::total_cmp);
        let median_excess_db = sorted_excess_db[sorted_excess_db.len() / 2];
        let reference_excess_db = median_excess_db
            .max(flank_mean_excess_db(&excess_db, peak_band_index, configuration))
            .max(0.0);
        let contrast_db =
            (peak_excess_db - reference_excess_db).min(configuration.frame_contrast_ceiling_db);
        self.evidence_db_seconds = (self.evidence_db_seconds
            + (contrast_db - configuration.evidence_reference_contrast_db) * self.hop_seconds)
            .max(0.0);
        let is_call_frame = contrast_db >= configuration.call_contrast_db;
        if !self.is_open && self.evidence_db_seconds == 0.0 {
            self.candidate = None;
        } else if !self.is_open && self.candidate.is_none() && is_call_frame {
            // The call starts at its first call-level frame, not where noise
            // flicker first lifted the evidence (the CUSUM change point).
            self.candidate = Some(CallCandidate {
                start_frame_index: self.frame_index,
                start_sample_index: frame_end_sample_index
                    .saturating_sub(self.stage1.analysis_window_samples as u64),
                band_low_index: peak_band_index,
                band_high_index: peak_band_index,
                peak_contrast_db: contrast_db,
            });
        }
        if let Some(candidate) = self.candidate.as_mut() {
            if is_call_frame {
                candidate.band_low_index = candidate.band_low_index.min(peak_band_index);
                candidate.band_high_index = candidate.band_high_index.max(peak_band_index);
                candidate.peak_contrast_db = candidate.peak_contrast_db.max(contrast_db);
            }
        }
        if let Some(diagnostics) = self.frame_diagnostics.as_mut() {
            diagnostics.push(SustainedNarrowbandFrameDiagnostics {
                frame_index: self.frame_index,
                frame_end_sample_index,
                contrast_db,
                evidence_db_seconds: self.evidence_db_seconds,
                peak_band_index,
            });
        }
        let Some(candidate) = self.candidate else {
            return;
        };
        if !self.is_open {
            if self.evidence_db_seconds >= configuration.open_evidence_db_seconds
                && self.frame_index - candidate.start_frame_index + 1 >= self.minimum_call_frames
            {
                self.is_open = true;
                self.frames_below_close = 0;
                self.last_active_end_sample_index = frame_end_sample_index;
                events.push(SustainedNarrowbandEvent::Opened {
                    frame_index: self.frame_index,
                    decision_sample_index: frame_end_sample_index,
                    call_start_sample_index: candidate.start_sample_index,
                    contrast_db,
                    evidence_db_seconds: self.evidence_db_seconds,
                });
            }
            return;
        }
        if is_call_frame {
            self.frames_below_close = 0;
            self.last_active_end_sample_index = frame_end_sample_index;
        } else {
            self.frames_below_close += 1;
        }
        let open_seconds = (frame_end_sample_index - candidate.start_sample_index) as f64
            / f64::from(self.stage1.input_sample_rate_hz);
        let reached_cap = open_seconds >= configuration.max_open_seconds;
        if !reached_cap && self.frames_below_close < self.close_release_frames {
            return;
        }
        let layouts = self.analyzer.band_layouts();
        events.push(SustainedNarrowbandEvent::Closed {
            frame_index: self.frame_index,
            decision_sample_index: frame_end_sample_index,
            call_start_sample_index: candidate.start_sample_index,
            call_end_sample_index: if reached_cap {
                frame_end_sample_index
            } else {
                self.last_active_end_sample_index
            },
            band_low_hz: layouts[candidate.band_low_index].low_edge_hz,
            band_high_hz: layouts[candidate.band_high_index].high_edge_hz,
            peak_contrast_db: candidate.peak_contrast_db,
            reached_max_open_seconds: reached_cap,
        });
        self.is_open = false;
        self.evidence_db_seconds = 0.0;
        self.candidate = None;
    }
}

#[cfg(test)]
#[path = "sustained_narrowband_detector_tests.rs"]
mod sustained_narrowband_detector_tests;

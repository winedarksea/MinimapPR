//! Several Stage-1 detectors side by side on one capture stream, one per
//! trigger band the session's sound categories need (Birds 1.5-10 kHz,
//! low band 80 Hz-4 kHz). Either detector opens a window: a 700 Hz engine
//! or rotor tone never reaches the Birds trigger band, so with one detector
//! the bird trigger gated every category. Each detector keeps its own noise
//! floor and history; only events and onsets are merged.

use super::configuration::{Stage1Configuration, Stage1DetectionMode};
use super::detector::{NoteOnset, Stage1Detector, Stage1Event};

/// How the bank merges what its detectors report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage1DetectorBankConfiguration {
    /// Two detectors marking one note place their onsets within a hop or
    /// two of each other; onsets closer than this are one note, and the
    /// stronger is kept, so a clip does not list a note twice.
    pub duplicate_onset_spacing_samples: u64,
}

/// Two 20 ms hops at 48 kHz: the low-band detector smooths over more frames,
/// so its onset of a shared note can trail the Birds detector's by a hop.
const DUPLICATE_ONSET_SPACING_TWO_HOPS_AT_48_KHZ: u64 = 1_920;

impl Default for Stage1DetectorBankConfiguration {
    fn default() -> Self {
        Self { duplicate_onset_spacing_samples: DUPLICATE_ONSET_SPACING_TWO_HOPS_AT_48_KHZ }
    }
}

pub struct Stage1DetectorBank {
    detectors: Vec<Stage1Detector>,
    configuration: Stage1DetectorBankConfiguration,
}

fn event_device_sample_index(event: &Stage1Event) -> u64 {
    match event {
        Stage1Event::TriggerOpened { device_sample_index, .. } | Stage1Event::TriggerClosed { device_sample_index, .. } => {
            *device_sample_index
        }
        Stage1Event::Onset(onset) => onset.device_sample_index,
    }
}

impl Stage1DetectorBank {
    /// One detector per distinct mode, in the order given. An empty list is
    /// allowed (nothing triggers) but session settings never produce one.
    pub fn for_modes(detection_modes: &[Stage1DetectionMode], configuration: Stage1DetectorBankConfiguration) -> Self {
        let mut distinct_modes: Vec<Stage1DetectionMode> = Vec::new();
        for mode in detection_modes {
            if !distinct_modes.contains(mode) {
                distinct_modes.push(*mode);
            }
        }
        Self {
            detectors: distinct_modes.into_iter().map(|mode| Stage1Detector::new(Stage1Configuration::for_mode(mode))).collect(),
            configuration,
        }
    }

    pub fn detection_modes(&self) -> Vec<Stage1DetectionMode> {
        self.detectors.iter().map(|detector| detector.configuration().detection_mode).collect()
    }

    pub fn detectors(&self) -> &[Stage1Detector] {
        &self.detectors
    }

    /// Any detector's trigger is open.
    pub fn trigger_is_open(&self) -> bool {
        self.detectors.iter().any(Stage1Detector::trigger_is_open)
    }

    /// Every detector's events for the block, in device-sample order (stable:
    /// a tie keeps the bank's detector order). Each detector's open/close
    /// pairs stay balanced; the window scheduler reads only the opens.
    pub fn process_pcm16_block(&mut self, first_device_sample_index: u64, block: &[i16]) -> Vec<Stage1Event> {
        let mut events: Vec<Stage1Event> =
            self.detectors.iter_mut().flat_map(|detector| detector.process_pcm16_block(first_device_sample_index, block)).collect();
        events.sort_by_key(event_device_sample_index);
        events
    }

    /// Onsets in `[start, end)` from every detector, ascending, with one
    /// note's duplicate onsets reduced to the strongest.
    pub fn onsets_in_device_range(&self, start: u64, end: u64) -> Vec<NoteOnset> {
        let mut onsets: Vec<NoteOnset> = self.detectors.iter().flat_map(|detector| detector.onsets_in_device_range(start, end)).collect();
        onsets.sort_by_key(|onset| onset.device_sample_index);
        let mut merged: Vec<NoteOnset> = Vec::with_capacity(onsets.len());
        for onset in onsets {
            match merged.last_mut() {
                Some(previous)
                    if onset.device_sample_index - previous.device_sample_index < self.configuration.duplicate_onset_spacing_samples =>
                {
                    if onset.positive_flux_db > previous.positive_flux_db {
                        *previous = onset;
                    }
                }
                _ => merged.push(onset),
            }
        }
        merged
    }
}

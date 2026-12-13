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
    /// Hops of margin on top of the stamp lag between detectors when one
    /// note's onsets from two detectors are paired (see
    /// `cross_detector_onset_tolerance_samples`).
    pub cross_detector_onset_margin_hops: u64,
}

impl Default for Stage1DetectorBankConfiguration {
    fn default() -> Self {
        Self { cross_detector_onset_margin_hops: 1 }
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

fn distinct_modes(detection_modes: &[Stage1DetectionMode]) -> Vec<Stage1DetectionMode> {
    let mut distinct = Vec::new();
    for mode in detection_modes {
        if !distinct.contains(mode) {
            distinct.push(*mode);
        }
    }
    distinct
}

/// One onset in the merge, with the detector it came from and whether a
/// note from another detector was already paired with it.
struct MergedOnset {
    onset: NoteOnset,
    detector_index: usize,
    paired: bool,
}

impl Stage1DetectorBank {
    /// One detector per distinct mode, in the order given. An empty list is
    /// allowed (nothing triggers) but session settings never produce one.
    pub fn for_modes(detection_modes: &[Stage1DetectionMode], configuration: Stage1DetectorBankConfiguration) -> Self {
        Self {
            detectors: distinct_modes(detection_modes).into_iter().map(|mode| Stage1Detector::new(Stage1Configuration::for_mode(mode))).collect(),
            configuration,
        }
    }

    /// Runs exactly `detection_modes` from now on. A detector whose mode
    /// stays keeps its noise floor, trigger state and onsets (a pending
    /// window still finds them); only added modes start fresh.
    pub fn set_detection_modes(&mut self, detection_modes: &[Stage1DetectionMode]) {
        let mut kept: Vec<Stage1Detector> = std::mem::take(&mut self.detectors);
        self.detectors = distinct_modes(detection_modes)
            .into_iter()
            .map(|mode| match kept.iter().position(|detector| detector.configuration().detection_mode == mode) {
                Some(index) => kept.swap_remove(index),
                None => Stage1Detector::new(Stage1Configuration::for_mode(mode)),
            })
            .collect();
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

    /// How far apart two detectors stamp one note. An onset is stamped at
    /// the flux peak, which trails the true onset by about half the analysis
    /// window: measured on a 3 kHz tone, the low band (8192) trails Birds
    /// (2048) by 1344-2304 samples across 5-100 ms rise times, below the
    /// half-window difference of 3072. One hop of margin on top.
    pub fn cross_detector_onset_tolerance_samples(&self) -> u64 {
        let windows = self.detectors.iter().map(|detector| detector.configuration().analysis_window_samples as u64);
        let (Some(longest), Some(shortest)) = (windows.clone().max(), windows.min()) else { return 0 };
        let hop = self.detectors.iter().map(|detector| detector.configuration().hop_length_samples as u64).max().unwrap_or(0);
        (longest - shortest) / 2 + self.configuration.cross_detector_onset_margin_hops * hop
    }

    /// Onsets in `[start, end)` from every detector, ascending, one per
    /// note (`merge_cross_detector_onsets`).
    pub fn onsets_in_device_range(&self, start: u64, end: u64) -> Vec<NoteOnset> {
        let per_detector: Vec<(usize, Vec<NoteOnset>)> = self
            .detectors
            .iter()
            .map(|detector| (detector.configuration().analysis_window_samples, detector.onsets_in_device_range(start, end)))
            .collect();
        merge_cross_detector_onsets(per_detector, self.cross_detector_onset_tolerance_samples())
    }
}

/// Merges `(analysis window, onsets)` per detector. An onset pairs with at
/// most one onset of another detector within `tolerance_samples` (never
/// with its own detector's, never chained), and a pair lists once: timed by
/// the shorter-window detector, whose stamp lags the true onset least, with
/// the larger flux of the two.
pub fn merge_cross_detector_onsets(mut per_detector: Vec<(usize, Vec<NoteOnset>)>, tolerance_samples: u64) -> Vec<NoteOnset> {
    per_detector.sort_by_key(|(analysis_window_samples, _)| *analysis_window_samples);
    let mut merged: Vec<MergedOnset> = Vec::new();
    for (detector_index, (_, onsets)) in per_detector.into_iter().enumerate() {
        for onset in onsets {
            let partner = merged
                .iter_mut()
                .filter(|entry| !entry.paired && entry.detector_index != detector_index)
                .map(|entry| (entry.onset.device_sample_index.abs_diff(onset.device_sample_index), entry))
                .filter(|(distance, _)| *distance <= tolerance_samples)
                .min_by_key(|(distance, _)| *distance)
                .map(|(_, entry)| entry);
            match partner {
                Some(entry) => {
                    entry.paired = true;
                    entry.onset.positive_flux_db = entry.onset.positive_flux_db.max(onset.positive_flux_db);
                }
                None => merged.push(MergedOnset { onset, detector_index, paired: false }),
            }
        }
    }
    let mut onsets: Vec<NoteOnset> = merged.into_iter().map(|entry| entry.onset).collect();
    onsets.sort_by_key(|onset| onset.device_sample_index);
    onsets
}

#[cfg(test)]
mod tests {
    use super::*;

    const BIRDS_WINDOW: usize = 2_048;
    const LOW_BAND_WINDOW: usize = 8_192;
    const TOLERANCE: u64 = 4_032;

    fn onset(device_sample_index: u64, positive_flux_db: f64) -> NoteOnset {
        NoteOnset { frame_index: 0, device_sample_index, positive_flux_db }
    }

    #[test]
    fn two_notes_of_one_detector_never_merge_through_another_detectors_onset() {
        let merged = merge_cross_detector_onsets(
            vec![(BIRDS_WINDOW, vec![onset(0, 10.0), onset(1_920, 9.0)]), (LOW_BAND_WINDOW, vec![onset(1_000, 12.0)])],
            TOLERANCE,
        );
        let stamps: Vec<u64> = merged.iter().map(|onset| onset.device_sample_index).collect();
        assert_eq!(stamps, vec![0, 1_920], "both Birds notes stay; the low-band onset pairs with one");
        assert_eq!((merged[0].positive_flux_db, merged[1].positive_flux_db), (10.0, 12.0), "it pairs with the nearer note and lends it the larger flux");
    }

    #[test]
    fn one_detector_alone_lists_every_onset() {
        let onsets = vec![onset(0, 10.0), onset(960, 9.0), onset(1_920, 8.0)];
        assert_eq!(merge_cross_detector_onsets(vec![(BIRDS_WINDOW, onsets.clone())], TOLERANCE), onsets);
    }

    #[test]
    fn a_lagging_low_band_stamp_pairs_and_the_birds_stamp_times_the_note() {
        let merged = merge_cross_detector_onsets(
            vec![(LOW_BAND_WINDOW, vec![onset(149_312, 8.5)]), (BIRDS_WINDOW, vec![onset(147_008, 12.3)])],
            TOLERANCE,
        );
        assert_eq!(merged, vec![onset(147_008, 12.3)]);
    }
}

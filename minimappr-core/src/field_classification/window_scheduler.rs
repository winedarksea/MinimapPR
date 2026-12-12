//! Stage-1 trigger → 3 s classification windows, on the device clock.
//!
//! Buffer-agnostic: the caller owns the rolling audio (the PWA's f32
//! `VecDeque`, the phone's PCM16 `NodeRollingAudioBuffer`) and tells the
//! scheduler which device indices it holds. A window that started while the
//! trigger was open is still cut after the trigger closes; while the
//! trigger stays open a new window starts every `hop_seconds`. A capture gap
//! drops pending windows, because a window spanning it would splice
//! unrelated audio and carry wrong sample timing.
//!
//! A trigger never moves a pending window: a bird repeating every 1–2 s
//! would otherwise push the window later forever and no window would be cut.
//! A trigger already covered by a pending (or just-cut) window is absorbed;
//! one too near that window's end queues its own window, which therefore
//! overlaps the previous by at most `window − pre_roll − coverage`. A
//! pending window reports the Stage-1 context of the strongest trigger
//! inside it, not merely of the first.
//!
//! That strongest trigger is also the window's *anchor onset*: the call time
//! the host matches phones on and centres clips at. Band, contrast and
//! anchor always come from the same trigger. A hop window (queued only
//! because the trigger stayed open) has no trigger of its own; it anchors on
//! the strongest Stage-1 onset inside it, or on nothing.

use std::collections::VecDeque;

use crate::stage1::{NoteOnset, Stage1Event};

use super::config::ClassificationWindowConfig;

/// A window ready for the classifier: where it sits on the device clock and
/// the Stage-1 context of the strongest trigger inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduledClassificationWindow {
    pub first_device_sample_index: u64,
    pub sample_count: usize,
    pub stage1_contrast_db: f32,
    pub stage1_active_band_hz: (f32, f32),
    /// Device index of the call onset this window stands for: the strongest
    /// trigger's opening (the one band and contrast came from), or for a hop
    /// window the strongest onset (`attach_stage1_onsets`). None: a hop
    /// window with no onset in it.
    pub anchor_onset_device_sample_index: Option<u64>,
    /// Stage-1 onsets inside the window, ascending, at most
    /// `maximum_reported_onsets_per_window` (filled by `attach_stage1_onsets`).
    pub onset_device_sample_indices: Vec<u64>,
}

/// A window start waiting for its audio, with the trigger that queued it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PendingWindowStart {
    first_index: u64,
    trigger_index: u64,
    /// Queued because the trigger stayed open, not by a trigger opening.
    from_hop: bool,
    contrast_db: f32,
    active_band_hz: (f32, f32),
    /// The trigger the context above came from (None: a hop window no
    /// stronger trigger has landed in yet).
    anchor_trigger_index: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationWindowScheduler {
    pre_roll_samples: u64,
    window_samples: usize,
    hop_samples: u64,
    post_trigger_coverage_samples: u64,
    maximum_pending_window_starts: usize,
    maximum_reported_onsets_per_window: usize,
    /// Ascending by `first_index`; the front is cut next.
    pending_starts: VecDeque<PendingWindowStart>,
    last_cut_first_index: Option<u64>,
    dropped_trigger_count: u64,
}

pub fn seconds_to_samples(seconds: f64, sample_rate_hz: u32) -> usize {
    (seconds * f64::from(sample_rate_hz)).round() as usize
}

impl ClassificationWindowScheduler {
    pub fn new(sample_rate_hz: u32, config: &ClassificationWindowConfig) -> Self {
        Self {
            pre_roll_samples: seconds_to_samples(config.pre_roll_seconds, sample_rate_hz) as u64,
            window_samples: seconds_to_samples(config.window_seconds, sample_rate_hz),
            hop_samples: seconds_to_samples(config.hop_seconds, sample_rate_hz) as u64,
            post_trigger_coverage_samples: seconds_to_samples(config.minimum_post_trigger_coverage_seconds, sample_rate_hz) as u64,
            maximum_pending_window_starts: config.maximum_pending_window_starts.max(1),
            maximum_reported_onsets_per_window: config.maximum_reported_onsets_per_window,
            pending_starts: VecDeque::new(),
            last_cut_first_index: None,
            dropped_trigger_count: 0,
        }
    }

    pub fn window_sample_count(&self) -> usize {
        self.window_samples
    }

    /// Triggers dropped because `maximum_pending_window_starts` were waiting.
    pub fn dropped_trigger_count(&self) -> u64 {
        self.dropped_trigger_count
    }

    fn covers(&self, window_first_index: u64, trigger_index: u64) -> bool {
        trigger_index >= window_first_index
            && trigger_index + self.post_trigger_coverage_samples <= window_first_index + self.window_samples as u64
    }

    /// Feed one block's Stage-1 events (only trigger openings matter).
    pub fn observe_stage1_events(&mut self, events: &[Stage1Event]) {
        for event in events {
            if let Stage1Event::TriggerOpened { device_sample_index, contrast_db, active_band_low_hz, active_band_high_hz, .. } = event {
                let trigger_index = *device_sample_index;
                let contrast_db = *contrast_db as f32;
                let active_band_hz = (*active_band_low_hz as f32, *active_band_high_hz as f32);
                self.adopt_stronger_trigger_context(trigger_index, contrast_db, active_band_hz);
                let covered = self.last_cut_first_index.is_some_and(|first_index| self.covers(first_index, trigger_index))
                    || self.pending_starts.back().is_some_and(|start| self.covers(start.first_index, trigger_index));
                if covered {
                    continue;
                }
                let start = PendingWindowStart {
                    first_index: trigger_index.saturating_sub(self.pre_roll_samples),
                    trigger_index,
                    from_hop: false,
                    contrast_db,
                    active_band_hz,
                    anchor_trigger_index: Some(trigger_index),
                };
                // A call opening just before a hop window takes that window's
                // place (earlier, with its pre-roll); moving a window earlier
                // can never starve it.
                if let Some(hop) = self.pending_starts.back_mut().filter(|pending| pending.from_hop && start.first_index < pending.first_index) {
                    *hop = PendingWindowStart { first_index: start.first_index.max(self.last_cut_first_index.unwrap_or(0)), ..start };
                    continue;
                }
                if self.pending_starts.len() >= self.maximum_pending_window_starts {
                    self.dropped_trigger_count += 1;
                    continue;
                }
                // Never before the newest window start: the queue stays ordered.
                let newest_first_index = self.pending_starts.back().map(|pending| pending.first_index).or(self.last_cut_first_index);
                self.pending_starts.push_back(PendingWindowStart { first_index: start.first_index.max(newest_first_index.unwrap_or(0)), ..start });
            }
        }
    }

    /// A pending window takes the Stage-1 context (band, contrast) of the
    /// strongest trigger inside it: a chirp round's faint trigger can open a
    /// window that then holds a loud call, and the call's band, not the
    /// chirp's, is what the classifier scores and the couple TDOA must use.
    fn adopt_stronger_trigger_context(&mut self, trigger_index: u64, contrast_db: f32, active_band_hz: (f32, f32)) {
        let window_samples = self.window_samples as u64;
        for pending in self.pending_starts.iter_mut() {
            let inside = trigger_index >= pending.first_index && trigger_index < pending.first_index + window_samples;
            if inside && contrast_db > pending.contrast_db {
                pending.contrast_db = contrast_db;
                pending.active_band_hz = active_band_hz;
                pending.anchor_trigger_index = Some(trigger_index);
            }
        }
    }

    /// The capture restarted at a new index: pending windows are dropped.
    pub fn on_capture_gap(&mut self) {
        self.pending_starts.clear();
        self.last_cut_first_index = None;
    }

    /// The next window whose audio is complete in `[buffer_first_index,
    /// buffer_end_index)`, at most one per call (one per capture block). A
    /// start already evicted from the buffer is clamped to its first sample.
    pub fn take_due_window(&mut self, buffer_first_index: u64, buffer_end_index: u64, trigger_open: bool) -> Option<ScheduledClassificationWindow> {
        let start = *self.pending_starts.front()?;
        let first_index = start.first_index.max(buffer_first_index);
        let end_index = first_index + self.window_samples as u64;
        if end_index > buffer_end_index {
            return None;
        }
        self.pending_starts.pop_front();
        self.last_cut_first_index = Some(first_index);
        // A clamped (late) window can cover triggers queued after it.
        while self.pending_starts.front().is_some_and(|next| self.covers(first_index, next.trigger_index)) {
            self.pending_starts.pop_front();
        }
        if trigger_open && self.pending_starts.is_empty() {
            self.pending_starts.push_back(PendingWindowStart {
                first_index: first_index + self.hop_samples,
                trigger_index: end_index,
                from_hop: true,
                anchor_trigger_index: None,
                ..start
            });
        }
        Some(ScheduledClassificationWindow {
            first_device_sample_index: first_index,
            sample_count: self.window_samples,
            stage1_contrast_db: start.contrast_db,
            stage1_active_band_hz: start.active_band_hz,
            anchor_onset_device_sample_index: start.anchor_trigger_index,
            onset_device_sample_indices: Vec::new(),
        })
    }

    /// Give a cut window its Stage-1 onsets (the caller's detector list, e.g.
    /// `Stage1Detector::onsets_in_device_range` over the window): the
    /// strongest `maximum_reported_onsets_per_window` inside it, in time
    /// order. A window without a trigger anchor anchors on the strongest.
    pub fn attach_stage1_onsets(&self, window: &mut ScheduledClassificationWindow, onsets: &[NoteOnset]) {
        let window_end = window.first_device_sample_index + window.sample_count as u64;
        let mut inside: Vec<&NoteOnset> = onsets
            .iter()
            .filter(|onset| onset.device_sample_index >= window.first_device_sample_index && onset.device_sample_index < window_end)
            .collect();
        inside.sort_by(|a, b| b.positive_flux_db.total_cmp(&a.positive_flux_db));
        if window.anchor_onset_device_sample_index.is_none() {
            window.anchor_onset_device_sample_index = inside.first().map(|onset| onset.device_sample_index);
        }
        let mut reported: Vec<u64> = inside.iter().take(self.maximum_reported_onsets_per_window).map(|onset| onset.device_sample_index).collect();
        reported.sort_unstable();
        window.onset_device_sample_indices = reported;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE_HZ: u32 = 48_000;

    fn opened_at(device_sample_index: u64) -> Stage1Event {
        Stage1Event::TriggerOpened {
            frame_index: 0,
            device_sample_index,
            contrast_db: 14.0,
            active_band_low_hz: 2_000.0,
            active_band_high_hz: 6_000.0,
        }
    }

    #[test]
    fn window_starts_one_pre_roll_before_the_trigger_and_waits_for_its_audio() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        scheduler.observe_stage1_events(&[opened_at(96_000)]);
        assert_eq!(scheduler.take_due_window(0, 96_000 + 100_000, true), None, "3 s window not complete yet");
        let window = scheduler.take_due_window(0, 72_000 + 144_000, true).expect("complete");
        assert_eq!(window.first_device_sample_index, 72_000);
        assert_eq!(window.sample_count, 144_000);
        assert_eq!(window.stage1_active_band_hz, (2_000.0, 6_000.0));
    }

    #[test]
    fn open_trigger_hops_and_a_closed_trigger_finishes_its_window() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        scheduler.observe_stage1_events(&[opened_at(24_000)]);
        let first = scheduler.take_due_window(0, 500_000, true).expect("first");
        let second = scheduler.take_due_window(0, 500_000, false).expect("started while open");
        let hop_samples = seconds_to_samples(ClassificationWindowConfig::default().hop_seconds, RATE_HZ) as u64;
        assert_eq!(second.first_device_sample_index - first.first_device_sample_index, hop_samples);
        assert_eq!(scheduler.take_due_window(0, 10_000_000, false), None, "trigger closed: no more windows");
    }

    /// Continuous song with the default hop shorter than the window: windows
    /// overlap by `window - hop`, each is cut within a block of its audio
    /// completing (no backlog builds), and any stretch of song up to the
    /// overlap long lies whole inside some window.
    #[test]
    fn continuous_song_is_tiled_by_overlapping_windows_cut_on_time() {
        let config = ClassificationWindowConfig::default();
        assert!(config.hop_seconds < config.window_seconds, "the default hop overlaps windows");
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &config);
        let block_samples = 960u64;
        let trigger_index = 48_000u64;
        let song_end_index = trigger_index + 10 * u64::from(RATE_HZ);
        let window_samples = scheduler.window_sample_count() as u64;
        let overlap_samples = window_samples - seconds_to_samples(config.hop_seconds, RATE_HZ) as u64;
        scheduler.observe_stage1_events(&[opened_at(trigger_index)]);
        let mut windows: Vec<u64> = Vec::new();
        let mut buffer_end_index = 0u64;
        while buffer_end_index < song_end_index + 2 * window_samples {
            buffer_end_index += block_samples;
            let trigger_open = buffer_end_index < song_end_index;
            if let Some(window) = scheduler.take_due_window(0, buffer_end_index, trigger_open) {
                let cut_late_by = buffer_end_index - (window.first_device_sample_index + window_samples);
                assert!(cut_late_by < block_samples, "window cut {cut_late_by} samples after its audio completed");
                windows.push(window.first_device_sample_index);
            }
        }
        assert!(windows.last().is_some_and(|&last| last + window_samples >= song_end_index), "windows reach the song's end: {windows:?}");
        for pair in windows.windows(2) {
            assert_eq!(pair[0] + window_samples - pair[1], overlap_samples, "consecutive windows overlap by window - hop");
        }
        let mut stretch_start = trigger_index;
        while stretch_start + overlap_samples <= song_end_index {
            let stretch_end = stretch_start + overlap_samples;
            assert!(
                windows.iter().any(|&first| first <= stretch_start && stretch_end <= first + window_samples),
                "song at {stretch_start}..{stretch_end} is cut by every window edge",
            );
            stretch_start += block_samples;
        }
    }

    #[test]
    fn gap_drops_the_trigger_and_an_evicted_start_is_clamped_to_the_buffer() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        scheduler.observe_stage1_events(&[opened_at(48_000)]);
        scheduler.on_capture_gap();
        assert_eq!(scheduler.take_due_window(0, 1_000_000, true), None);
        scheduler.observe_stage1_events(&[opened_at(48_000)]);
        let window = scheduler.take_due_window(30_000, 400_000, true).expect("clamped");
        assert_eq!(window.first_device_sample_index, 30_000);
    }

    #[test]
    fn a_trigger_while_a_window_waits_does_not_delay_it() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        scheduler.observe_stage1_events(&[opened_at(96_000)]);
        scheduler.observe_stage1_events(&[opened_at(96_000 + 57_600)]);
        let window = scheduler.take_due_window(0, 72_000 + 144_000, false).expect("cut on schedule");
        assert_eq!(window.first_device_sample_index, 72_000, "the second call (1.2 s later) is inside it");
        assert_eq!(scheduler.take_due_window(0, 10_000_000, false), None, "covered: no second window");
    }

    #[test]
    fn pending_starts_are_bounded_and_overflow_is_counted() {
        let config = ClassificationWindowConfig::default();
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &config);
        let spacing = 3 * u64::from(RATE_HZ);
        let triggers: Vec<Stage1Event> = (1..=(config.maximum_pending_window_starts as u64 + 2)).map(|k| opened_at(k * spacing)).collect();
        scheduler.observe_stage1_events(&triggers);
        assert_eq!(scheduler.dropped_trigger_count(), 2);
        let mut cut = 0;
        while scheduler.take_due_window(0, 100 * spacing, false).is_some() {
            cut += 1;
        }
        assert_eq!(cut, config.maximum_pending_window_starts);
    }

    /// One call: the trigger opens at `start_s` and stays open `CALL_SECONDS`.
    const CALL_SECONDS: f64 = 0.4;
    const BLOCK_SAMPLES: u64 = 960;
    const ROLLING_BUFFER_SECONDS: u64 = 12;

    /// Drive the scheduler block by block over calls repeating every
    /// `period_s` from 1 s to 16 s; returns (call starts, window starts).
    fn windows_for_repeating_calls(period_s: f64) -> (Vec<f64>, Vec<u64>) {
        let config = ClassificationWindowConfig::default();
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &config);
        let rate = f64::from(RATE_HZ);
        let call_starts: Vec<f64> = (0..).map(|k| 1.0 + f64::from(k) * period_s).take_while(|start| *start < 16.0).collect();
        let mut windows = Vec::new();
        let mut block_first = 0u64;
        while block_first < 22 * u64::from(RATE_HZ) {
            let block_end = block_first + BLOCK_SAMPLES;
            let events: Vec<Stage1Event> = call_starts
                .iter()
                .map(|start| (start * rate) as u64)
                .filter(|index| (block_first..block_end).contains(index))
                .map(opened_at)
                .collect();
            scheduler.observe_stage1_events(&events);
            let end_s = block_end as f64 / rate;
            let trigger_open = call_starts.iter().any(|start| end_s >= *start && end_s < start + CALL_SECONDS);
            let buffer_first = block_end.saturating_sub(ROLLING_BUFFER_SECONDS * u64::from(RATE_HZ));
            if let Some(window) = scheduler.take_due_window(buffer_first, block_end, trigger_open) {
                windows.push(window.first_device_sample_index);
            }
            block_first = block_end;
        }
        (call_starts, windows)
    }

    #[test]
    fn calls_repeating_every_one_to_two_seconds_are_all_classified() {
        let config = ClassificationWindowConfig::default();
        let rate = f64::from(RATE_HZ);
        let minimum_spacing_s = config.window_seconds - config.pre_roll_seconds - config.minimum_post_trigger_coverage_seconds;
        for period_s in [1.2, 1.5, 2.0] {
            let (calls, windows) = windows_for_repeating_calls(period_s);
            assert!(windows.len() >= (15.0 / config.window_seconds) as usize, "period {period_s} s: windows {windows:?}");
            for call_s in &calls {
                let covered = windows.iter().any(|first| {
                    let first_s = *first as f64 / rate;
                    *call_s >= first_s && call_s + CALL_SECONDS <= first_s + config.window_seconds
                });
                assert!(covered, "period {period_s} s: call at {call_s} s in no window {:?}", windows.iter().map(|w| *w as f64 / rate).collect::<Vec<_>>());
            }
            for pair in windows.windows(2) {
                let spacing_s = (pair[1] - pair[0]) as f64 / rate;
                assert!(spacing_s >= minimum_spacing_s - 1e-9, "period {period_s} s: windows {spacing_s} s apart overlap too much");
            }
        }
    }

    #[test]
    fn a_window_reports_the_strongest_trigger_inside_it() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        let faint_chirp = Stage1Event::TriggerOpened { frame_index: 0, device_sample_index: 48_000, contrast_db: 7.0, active_band_low_hz: 9_455.0, active_band_high_hz: 10_237.0 };
        scheduler.observe_stage1_events(&[faint_chirp]);
        // A loud call 2.2 s later: inside the chirp's window, too late to be covered.
        scheduler.observe_stage1_events(&[opened_at(48_000 + 105_600)]);
        let first = scheduler.take_due_window(0, 1_000_000, false).expect("chirp-opened window");
        assert_eq!(first.first_device_sample_index, 24_000);
        assert_eq!((first.stage1_contrast_db, first.stage1_active_band_hz), (14.0, (2_000.0, 6_000.0)), "the call's context");
        assert_eq!(first.anchor_onset_device_sample_index, Some(48_000 + 105_600), "anchor is the trigger band and contrast came from");
        let second = scheduler.take_due_window(0, 1_000_000, false).expect("the call's own window");
        assert_eq!(second.first_device_sample_index, 48_000 + 105_600 - 24_000);
        assert_eq!(second.anchor_onset_device_sample_index, Some(48_000 + 105_600), "both windows anchor on the one call");
    }

    #[test]
    fn a_weaker_later_trigger_keeps_the_first_triggers_anchor() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        scheduler.observe_stage1_events(&[opened_at(96_000)]);
        let weaker = Stage1Event::TriggerOpened { frame_index: 0, device_sample_index: 96_000 + 57_600, contrast_db: 9.0, active_band_low_hz: 3_000.0, active_band_high_hz: 4_000.0 };
        scheduler.observe_stage1_events(&[weaker]);
        let window = scheduler.take_due_window(0, 1_000_000, false).expect("cut");
        assert_eq!(window.anchor_onset_device_sample_index, Some(96_000));
        assert_eq!((window.stage1_contrast_db, window.stage1_active_band_hz), (14.0, (2_000.0, 6_000.0)));
    }

    fn onset_at(device_sample_index: u64, positive_flux_db: f64) -> NoteOnset {
        NoteOnset { frame_index: 0, device_sample_index, positive_flux_db }
    }

    #[test]
    fn a_hop_window_anchors_on_its_strongest_onset_or_on_nothing() {
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &ClassificationWindowConfig::default());
        scheduler.observe_stage1_events(&[opened_at(24_000)]);
        let mut first = scheduler.take_due_window(0, 500_000, true).expect("first");
        scheduler.attach_stage1_onsets(&mut first, &[onset_at(30_000, 20.0)]);
        assert_eq!(first.anchor_onset_device_sample_index, Some(24_000), "a trigger anchor is never replaced by an onset");
        let hop = scheduler.take_due_window(0, 500_000, false).expect("hop window");
        let hop_start = hop.first_device_sample_index;
        assert_eq!(hop.anchor_onset_device_sample_index, None);
        let mut silent_hop = hop.clone();
        scheduler.attach_stage1_onsets(&mut silent_hop, &[onset_at(30_000, 20.0)]);
        assert_eq!(silent_hop.anchor_onset_device_sample_index, None, "no onset inside: no anchor");
        let mut sung_hop = hop;
        scheduler.attach_stage1_onsets(&mut sung_hop, &[onset_at(hop_start + 1_000, 6.0), onset_at(hop_start + 50_000, 12.0)]);
        assert_eq!(sung_hop.anchor_onset_device_sample_index, Some(hop_start + 50_000));
        assert_eq!(sung_hop.onset_device_sample_indices, vec![hop_start + 1_000, hop_start + 50_000]);
    }

    #[test]
    fn reported_onsets_keep_the_strongest_in_time_order() {
        let config = ClassificationWindowConfig::default();
        let mut scheduler = ClassificationWindowScheduler::new(RATE_HZ, &config);
        scheduler.observe_stage1_events(&[opened_at(96_000)]);
        let mut window = scheduler.take_due_window(0, 1_000_000, false).expect("cut");
        let count = config.maximum_reported_onsets_per_window as u64 + 3;
        // Flux rises with time, so the earliest three are the faintest.
        let onsets: Vec<NoteOnset> = (0..count).map(|k| onset_at(80_000 + k * 4_800, k as f64)).collect();
        scheduler.attach_stage1_onsets(&mut window, &onsets);
        let expected: Vec<u64> = (3..count).map(|k| 80_000 + k * 4_800).collect();
        assert_eq!(window.onset_device_sample_indices, expected);
    }
}

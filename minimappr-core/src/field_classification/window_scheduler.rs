//! Stage-1 trigger → 3 s classification windows, on the device clock.
//!
//! Buffer-agnostic: the caller owns the rolling audio (the PWA's f32
//! `VecDeque`, the phone's PCM16 `NodeRollingAudioBuffer`) and tells the
//! scheduler which device indices it holds. A window that started while the
//! trigger was open is still cut after the trigger closes; while the
//! trigger stays open a new window starts every `hop_seconds`. A capture gap
//! drops the open trigger, because a window spanning it would splice
//! unrelated audio and carry wrong sample timing.

use crate::stage1::Stage1Event;

use super::config::ClassificationWindowConfig;

/// A window ready for the classifier: where it sits on the device clock and
/// the Stage-1 context of the trigger that opened it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduledClassificationWindow {
    pub first_device_sample_index: u64,
    pub sample_count: usize,
    pub stage1_contrast_db: f32,
    pub stage1_active_band_hz: (f32, f32),
}

/// The trigger the next window belongs to.
#[derive(Debug, Clone, Copy, PartialEq)]
struct OpenTriggerContext {
    next_window_first_index: u64,
    contrast_db: f32,
    active_band_hz: (f32, f32),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationWindowScheduler {
    pre_roll_samples: u64,
    window_samples: usize,
    hop_samples: u64,
    open_trigger: Option<OpenTriggerContext>,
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
            open_trigger: None,
        }
    }

    pub fn window_sample_count(&self) -> usize {
        self.window_samples
    }

    /// Feed one block's Stage-1 events (only trigger openings matter).
    pub fn observe_stage1_events(&mut self, events: &[Stage1Event]) {
        for event in events {
            if let Stage1Event::TriggerOpened { device_sample_index, contrast_db, active_band_low_hz, active_band_high_hz, .. } = event {
                self.open_trigger = Some(OpenTriggerContext {
                    next_window_first_index: device_sample_index.saturating_sub(self.pre_roll_samples),
                    contrast_db: *contrast_db as f32,
                    active_band_hz: (*active_band_low_hz as f32, *active_band_high_hz as f32),
                });
            }
        }
    }

    /// The capture restarted at a new index: the open trigger is dropped.
    pub fn on_capture_gap(&mut self) {
        self.open_trigger = None;
    }

    /// The next window whose audio is complete in `[buffer_first_index,
    /// buffer_end_index)`, at most one per call (one per capture block).
    pub fn take_due_window(&mut self, buffer_first_index: u64, buffer_end_index: u64, trigger_open: bool) -> Option<ScheduledClassificationWindow> {
        let context = self.open_trigger.as_mut()?;
        let first_index = context.next_window_first_index.max(buffer_first_index);
        if first_index + self.window_samples as u64 > buffer_end_index {
            return None;
        }
        let window = ScheduledClassificationWindow {
            first_device_sample_index: first_index,
            sample_count: self.window_samples,
            stage1_contrast_db: context.contrast_db,
            stage1_active_band_hz: context.active_band_hz,
        };
        context.next_window_first_index = first_index + self.hop_samples;
        if !trigger_open {
            self.open_trigger = None;
        }
        Some(window)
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
        assert_eq!(second.first_device_sample_index - first.first_device_sample_index, 144_000);
        assert_eq!(scheduler.take_due_window(0, 10_000_000, false), None, "trigger closed: no more windows");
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
}

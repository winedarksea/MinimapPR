//! The node's PCM16 rolling buffer on the 48 kHz device clock, plus the
//! Stage-1 detectors (Birds and/or low band, per the session's sound
//! categories) fed from the same blocks. Implements the core's
//! `NodeAudioWindowSource` so the state machine can answer readiness queries
//! and clip requests without the shell copying audio across the FFI.

use minimappr_core::clip_codec::DecimationFilterId;
use minimappr_core::mesh::node_state_machine::{EncodedLocalClip, LocalAudioReadiness, LocalReadinessWindow, NodeAudioWindowSource};
use minimappr_core::protocol::detection_messages::{ClipOnset, WindowContaminationCheck};
use minimappr_core::stage1::{NoteOnset, Stage1DetectionMode, Stage1DetectorBank, Stage1DetectorBankConfiguration, Stage1Event};

use crate::clip_codec::encode_clip_from_rolling_buffer_slice;
use minimappr_core::mesh::device_motion::{DeviceMotionConfig, SensorFrameRing};
use minimappr_core::protocol::detection_messages::SensorFrameSample;

/// Compaction slack as a fraction of the retained span: the front is drained
/// only once this much extra audio piles up, so the memmove cost is paid
/// every few seconds instead of on every 20 ms capture block.
const COMPACTION_SLACK_FRACTION_OF_RETAINED_SPAN: usize = 4;

pub struct NodeRollingAudioBuffer {
    retained_sample_count: usize,
    samples: Vec<i16>,
    first_buffered_device_sample_index: u64,
    capture_gap_count: u64,
    stage1_detectors: Stage1DetectorBank,
    /// Motion frames on the same device timeline, attached to clips.
    sensor_frames: SensorFrameRing,
}

impl NodeRollingAudioBuffer {
    pub fn new(retained_sample_count: usize, stage1_detection_modes: &[Stage1DetectionMode]) -> Self {
        Self {
            retained_sample_count,
            samples: Vec::with_capacity(
                retained_sample_count + retained_sample_count / COMPACTION_SLACK_FRACTION_OF_RETAINED_SPAN,
            ),
            first_buffered_device_sample_index: 0,
            capture_gap_count: 0,
            stage1_detectors: Stage1DetectorBank::for_modes(stage1_detection_modes, Stage1DetectorBankConfiguration::default()),
            sensor_frames: SensorFrameRing::new(&DeviceMotionConfig::default()),
        }
    }

    /// A motion frame already mapped to the device timeline (`report_motion`).
    pub fn record_sensor_frame(&mut self, frame: SensorFrameSample) {
        self.sensor_frames.push(frame);
    }

    /// Runs `detection_modes` from now on (the session's categories changed
    /// them): a detector whose mode stays keeps its floor, trigger and
    /// onsets, so a pending window still finds them; buffered audio is kept.
    pub fn set_stage1_detection_modes(&mut self, detection_modes: &[Stage1DetectionMode]) {
        self.stage1_detectors.set_detection_modes(detection_modes);
    }

    pub fn stage1_detection_modes(&self) -> Vec<Stage1DetectionMode> {
        self.stage1_detectors.detection_modes()
    }

    /// Device index one past the newest buffered sample (0 before capture).
    pub fn next_device_sample_index(&self) -> u64 {
        self.first_buffered_device_sample_index + self.samples.len() as u64
    }

    pub fn capture_gap_count(&self) -> u64 {
        self.capture_gap_count
    }

    pub fn stage1_trigger_is_open(&self) -> bool {
        self.stage1_detectors.trigger_is_open()
    }

    /// Stage-1 onsets in `[start, end)` (a classification window's onsets),
    /// every running detector's, one per note.
    pub fn stage1_onsets_in_device_range(&self, start: u64, end: u64) -> Vec<NoteOnset> {
        self.stage1_detectors.onsets_in_device_range(start, end)
    }

    /// Appends a capture block. A block that does not continue the buffer
    /// restarts it: a clip spanning a gap would carry wrong sample timing,
    /// which is worse for TDOA than having no clip.
    pub fn push_capture_block(&mut self, first_device_sample_index: u64, block: &[i16]) -> Vec<Stage1Event> {
        if !self.samples.is_empty() && first_device_sample_index != self.next_device_sample_index() {
            self.capture_gap_count += 1;
            self.samples.clear();
        }
        if self.samples.is_empty() {
            self.first_buffered_device_sample_index = first_device_sample_index;
        }
        self.samples.extend_from_slice(block);
        let compaction_threshold =
            self.retained_sample_count + self.retained_sample_count / COMPACTION_SLACK_FRACTION_OF_RETAINED_SPAN;
        if self.samples.len() > compaction_threshold {
            let excess = self.samples.len() - self.retained_sample_count;
            self.samples.drain(..excess);
            self.first_buffered_device_sample_index += excess as u64;
        }
        self.stage1_detectors.process_pcm16_block(first_device_sample_index, block)
    }

    /// Stage-1 broadband noise-floor RMS (full scale 1.0): the LOCO fill
    /// level. Every detector tracks the same broadband floor; the lowest is
    /// least lifted by calls. `None` with no detector running.
    pub fn noise_fill_rms(&self) -> Option<f32> {
        self.stage1_detectors.detectors().iter().map(|detector| detector.noise_fill_rms()).min_by(f32::total_cmp)
    }

    /// Full-scale-normalised copy of a buffered window, for chirp detection
    /// outside the device lock. `None` unless the whole window is buffered.
    pub fn copy_window_as_f32(&self, window_first_device_sample_index: u64, window_sample_count: usize) -> Option<Vec<f32>> {
        let window_end_exclusive = window_first_device_sample_index.checked_add(window_sample_count as u64)?;
        if window_sample_count == 0 || !self.window_is_buffered(window_first_device_sample_index, window_end_exclusive) {
            return None;
        }
        let start = (window_first_device_sample_index - self.first_buffered_device_sample_index) as usize;
        Some(crate::chirp_detector::pcm16_to_unit_f32(&self.samples[start..start + window_sample_count]))
    }

    /// Oldest device index still buffered.
    pub fn first_buffered_device_sample_index(&self) -> u64 {
        self.first_buffered_device_sample_index
    }

    fn window_is_buffered(&self, window_first: u64, window_end_exclusive: u64) -> bool {
        !self.samples.is_empty()
            && window_first >= self.first_buffered_device_sample_index
            && window_end_exclusive <= self.next_device_sample_index()
    }
}

impl NodeAudioWindowSource for NodeRollingAudioBuffer {
    /// Copies the window only: measuring it here would run the band filters
    /// under the device lock the capture thread waits on
    /// (`mesh_device_readiness`).
    fn readiness_window(&self, centre_device_sample_index: u64, half_window_samples: u32) -> LocalReadinessWindow {
        // Indices can come from a remote host's request: overflow must read as
        // "not buffered", never panic (a panic would poison the node mutex).
        let window_first = centre_device_sample_index.saturating_sub(u64::from(half_window_samples));
        let Some(window_end_exclusive) = centre_device_sample_index
            .checked_add(u64::from(half_window_samples))
            .filter(|&window_end_exclusive| self.window_is_buffered(window_first, window_end_exclusive))
        else {
            return LocalReadinessWindow::Answered(LocalAudioReadiness::not_buffered());
        };
        let start = (window_first - self.first_buffered_device_sample_index) as usize;
        let end = (window_end_exclusive - self.first_buffered_device_sample_index) as usize;
        LocalReadinessWindow::CopiedForMeasurement {
            window_pcm16: self.samples[start..end].to_vec(),
            // No on-device voice detector yet: say so rather than claim clear.
            speech: WindowContaminationCheck::NotMeasured,
        }
    }

    fn encode_clip(&self, window_first_device_sample_index: u64, window_sample_count: u32, decimation_filter_id: u8) -> Option<EncodedLocalClip> {
        let window_end_exclusive = window_first_device_sample_index.checked_add(u64::from(window_sample_count))?;
        if window_sample_count == 0 || !self.window_is_buffered(window_first_device_sample_index, window_end_exclusive) {
            return None;
        }
        let decimation_filter_id = DecimationFilterId::from_wire_byte(decimation_filter_id)?;
        let clip_container = encode_clip_from_rolling_buffer_slice(
            &self.samples,
            self.first_buffered_device_sample_index,
            window_first_device_sample_index,
            window_sample_count,
            decimation_filter_id,
        )
        .ok()?;
        let onsets = self
            .stage1_detectors
            .onsets_in_device_range(window_first_device_sample_index, window_end_exclusive)
            .into_iter()
            .map(|onset| ClipOnset {
                device_sample_index: onset.device_sample_index,
                positive_flux_db: onset.positive_flux_db as f32,
            })
            .collect();
        Some(EncodedLocalClip {
            clip_container,
            onsets,
            sensor_frames: self.sensor_frames.frames_for_clip(window_first_device_sample_index, window_end_exclusive),
        })
    }

    fn holds_window(&self, window_first_device_sample_index: u64, window_sample_count: u32) -> bool {
        window_sample_count > 0
            && window_first_device_sample_index
                .checked_add(u64::from(window_sample_count))
                .is_some_and(|window_end_exclusive| self.window_is_buffered(window_first_device_sample_index, window_end_exclusive))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RETAINED_SAMPLES: usize = 48_000;
    const BLOCK_SAMPLES: usize = 960;
    use minimappr_core::mesh::config::{ClipReadinessMeasurementConfig, DEVICE_SAMPLE_RATE_HZ};
    use minimappr_core::mesh::node_state_machine::PendingReadinessMeasurement;
    use minimappr_core::protocol::detection_messages::ReadinessAnswer;
    use minimappr_core::protocol::wire_codes::FrequencyBandHz;
    use minimappr_core::protocol::{FieldMessage, NodeId};

    const BIRD_BAND: FrequencyBandHz = FrequencyBandHz { low_hz: 1_500.0, high_hz: 10_000.0 };

    fn is_buffered(buffer: &NodeRollingAudioBuffer, centre: u64, half_window: u32) -> bool {
        matches!(buffer.readiness_window(centre, half_window), LocalReadinessWindow::CopiedForMeasurement { .. })
    }

    /// What the device sends for a window: measured off the buffer, as
    /// `mesh_device_readiness` does after releasing the lock.
    fn answer_for(buffer: &NodeRollingAudioBuffer, centre: u64, half_window: u32) -> ReadinessAnswer {
        let unmeasured_answer = ReadinessAnswer {
            query_id: 1,
            node_id: NodeId(2),
            clock_in_sync: true,
            audio_still_buffered: false,
            speech: WindowContaminationCheck::NotMeasured,
            handling_noise: WindowContaminationCheck::NotMeasured,
            in_band_level_over_floor_db: None,
        };
        let LocalReadinessWindow::CopiedForMeasurement { window_pcm16, speech } = buffer.readiness_window(centre, half_window) else {
            return unmeasured_answer;
        };
        let pending = PendingReadinessMeasurement {
            unmeasured_answer: ReadinessAnswer { audio_still_buffered: true, speech, ..unmeasured_answer },
            host_node_id: NodeId(1),
            window_pcm16,
            band: BIRD_BAND,
            measurement_config: ClipReadinessMeasurementConfig::default(),
        };
        match pending.measure_into_answer().message {
            FieldMessage::ReadinessAnswer(answer) => answer,
            other => panic!("not an answer: {other:?}"),
        }
    }

    fn filled_buffer(block_count: usize) -> NodeRollingAudioBuffer {
        let mut buffer = NodeRollingAudioBuffer::new(RETAINED_SAMPLES, &[Stage1DetectionMode::Birds]);
        for block_index in 0..block_count {
            buffer.push_capture_block((block_index * BLOCK_SAMPLES) as u64, &[0; BLOCK_SAMPLES]);
        }
        buffer
    }

    #[test]
    fn retained_span_is_bounded_and_tracks_device_index() {
        let total_blocks = 200;
        let buffer = filled_buffer(total_blocks);
        assert_eq!(buffer.next_device_sample_index(), (total_blocks * BLOCK_SAMPLES) as u64);
        assert!(buffer.samples.len() <= RETAINED_SAMPLES + RETAINED_SAMPLES / COMPACTION_SLACK_FRACTION_OF_RETAINED_SPAN);
        assert_eq!(buffer.capture_gap_count(), 0);
    }

    #[test]
    fn gap_restarts_buffer_and_old_windows_are_not_ready() {
        let mut buffer = filled_buffer(10);
        let after_gap = buffer.next_device_sample_index() + BLOCK_SAMPLES as u64;
        buffer.push_capture_block(after_gap, &[0; BLOCK_SAMPLES]);
        assert_eq!(buffer.capture_gap_count(), 1);
        assert!(!is_buffered(&buffer, BLOCK_SAMPLES as u64, 100));
        assert!(is_buffered(&buffer, after_gap + 480, 100));
    }

    #[test]
    fn overflowing_remote_window_indices_are_not_buffered_and_do_not_panic() {
        let buffer = filled_buffer(10);
        assert!(!is_buffered(&buffer, u64::MAX, u32::MAX));
        let filter = DecimationFilterId::BirdBandWithRumbleCut.wire_byte();
        assert!(buffer.encode_clip(u64::MAX - 10, u32::MAX, filter).is_none());
        assert!(buffer.encode_clip(0, 0, filter).is_none());
    }

    #[test]
    fn buffered_window_is_measured_and_unbuffered_is_not_measured() {
        let mut buffer = NodeRollingAudioBuffer::new(RETAINED_SAMPLES, &[Stage1DetectionMode::Birds]);
        let tone_hz = 4_000.0;
        for block_index in 0..40 {
            let first = block_index * BLOCK_SAMPLES;
            // A tone in the second half only, so the window has a floor.
            let amplitude = if block_index >= 20 { 3_000.0 } else { 3.0 };
            let block: Vec<i16> = (0..BLOCK_SAMPLES)
                .map(|offset| {
                    let time_s = (first + offset) as f64 / DEVICE_SAMPLE_RATE_HZ;
                    (amplitude * (2.0 * std::f64::consts::PI * tone_hz * time_s).sin()) as i16
                })
                .collect();
            buffer.push_capture_block(first as u64, &block);
        }
        let centre = (20 * BLOCK_SAMPLES) as u64;
        let half_window = (15 * BLOCK_SAMPLES) as u32;
        let LocalReadinessWindow::CopiedForMeasurement { window_pcm16, .. } = buffer.readiness_window(centre, half_window) else {
            panic!("window buffered");
        };
        let first = (centre - u64::from(half_window)) as usize;
        assert_eq!(window_pcm16, buffer.samples[first..first + 2 * half_window as usize], "an exact copy, unmeasured");
        let ready = answer_for(&buffer, centre, half_window);
        assert!(ready.audio_still_buffered);
        assert_eq!(ready.speech, WindowContaminationCheck::NotMeasured);
        assert_eq!(ready.handling_noise, WindowContaminationCheck::Clear);
        assert!(ready.in_band_level_over_floor_db.expect("measured") > 40.0);
        let gone = answer_for(&buffer, u64::MAX - 1, 100);
        assert_eq!(gone.handling_noise, WindowContaminationCheck::NotMeasured);
        assert_eq!(gone.in_band_level_over_floor_db, None);
    }

    #[test]
    fn window_copy_requires_the_whole_window_buffered() {
        let mut buffer = NodeRollingAudioBuffer::new(RETAINED_SAMPLES, &[Stage1DetectionMode::Birds]);
        buffer.push_capture_block(0, &[i16::MAX; BLOCK_SAMPLES]);
        let window = buffer.copy_window_as_f32(10, 100).expect("buffered");
        assert_eq!(window.len(), 100);
        assert!((window[0] - 1.0).abs() < 1e-6);
        assert!(buffer.copy_window_as_f32(BLOCK_SAMPLES as u64 - 10, 100).is_none());
        assert!(buffer.copy_window_as_f32(u64::MAX - 5, 100).is_none());
    }

    #[test]
    fn buffered_window_encodes_a_clip() {
        let buffer = filled_buffer(50);
        let clip = buffer
            .encode_clip(9_600, 9_600, DecimationFilterId::BirdBandWithRumbleCut.wire_byte())
            .expect("clip");
        assert!(!clip.clip_container.is_empty());
    }

    #[test]
    fn a_clip_carries_the_sensor_frames_of_its_span_only() {
        let mut buffer = filled_buffer(50);
        for device_sample_index in (0..48_000).step_by(12_000) {
            buffer.record_sensor_frame(SensorFrameSample {
                device_sample_index,
                orientation_quaternion: [1.0, 0.0, 0.0, 0.0],
                linear_acceleration_m_per_s2: [device_sample_index as f32 / 12_000.0, 0.0, 0.0],
                pressure_hectopascal: None,
            });
        }
        let clip = buffer
            .encode_clip(10_000, 20_000, DecimationFilterId::BirdBandWithRumbleCut.wire_byte())
            .expect("clip");
        let carried: Vec<u64> = clip.sensor_frames.iter().map(|frame| frame.device_sample_index).collect();
        assert_eq!(carried, vec![12_000, 24_000], "frames inside [10 000, 30 000) only");
    }
}

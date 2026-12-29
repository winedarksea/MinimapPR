//! Per-packet clock evidence on `raw_audio_frame` events.
//!
//! Decode merges an upload's contiguous firmware frames into one segment, so
//! the event's own `start_time_ns` hides every later packet time. Python's
//! capture sessions store `packet_frames` in the calibration bundle
//! (`minimappr/calibration/frame_timing.py`); reader:
//! `minimappr/core/captured_packet_timing.py`.

use minimappr_core::localization_sensor_entry::NodeTimeQuality;
use minimappr_core::packet_frame_timing::PacketFrameTiming;
use serde::Serialize;

const NANOSECONDS_PER_SECOND: i128 = 1_000_000_000;

#[derive(Debug, Serialize)]
pub(super) struct RawAudioPacketFrame {
    sample_offset: usize,
    sample_count: usize,
    /// The packet's own timestamp when `start_time_is_packet_time`, else the
    /// segment's receipt-derived start advanced to this frame.
    start_time_ns: u64,
    start_time_is_packet_time: bool,
    /// Null when the packet named no clock class this server knows.
    time_quality: Option<NodeTimeQuality>,
    sequence: Option<u64>,
    holdover_active: Option<bool>,
    holdover_age_ms: Option<u32>,
    predicted_clock_error_ns: Option<u32>,
    boot_id: Option<u32>,
}

pub(super) fn raw_audio_frame_packet_frames(
    frame_timing: &[PacketFrameTiming],
    segment_sample_count: usize,
    sample_rate_hz: u32,
    segment_start_time_ns: i128,
    timed_by_receipt: bool,
) -> Vec<RawAudioPacketFrame> {
    let next_offsets = frame_timing
        .iter()
        .skip(1)
        .map(|next| next.sample_offset)
        .chain([segment_sample_count]);
    frame_timing
        .iter()
        .zip(next_offsets)
        .map(|(frame, end_offset)| {
            let packet_time_ns = frame.packet_timestamp_ns.filter(|_| !timed_by_receipt);
            let start_time_ns = packet_time_ns.unwrap_or_else(|| {
                segment_start_time_ns
                    + frame.sample_offset as i128 * NANOSECONDS_PER_SECOND
                        / i128::from(sample_rate_hz.max(1))
            });
            let holdover = frame.reported_clock_holdover;
            RawAudioPacketFrame {
                sample_offset: frame.sample_offset,
                sample_count: end_offset.saturating_sub(frame.sample_offset),
                start_time_ns: u64::try_from(start_time_ns.max(0)).unwrap_or(u64::MAX),
                start_time_is_packet_time: packet_time_ns.is_some(),
                time_quality: Some(frame.time_quality)
                    .filter(|quality| *quality != NodeTimeQuality::Unknown),
                sequence: frame.sequence,
                holdover_active: holdover.map(|holdover| holdover.active),
                holdover_age_ms: holdover.and_then(|holdover| holdover.age_ms),
                predicted_clock_error_ns: holdover.and_then(|holdover| holdover.predicted_error_ns),
                boot_id: frame.boot_id,
            }
        })
        .collect()
}

/// Channels the operator polarity override inverted in the published audio.
pub(super) fn inverted_channel_indices(flipped_channel_mask: u64, channel_count: usize) -> Vec<usize> {
    (0..channel_count.min(u64::BITS as usize))
        .filter(|channel_index| flipped_channel_mask & (1_u64 << channel_index) != 0)
        .collect()
}

#[cfg(test)]
#[path = "raw_audio_frame_packet_timing_tests.rs"]
mod raw_audio_frame_packet_timing_tests;

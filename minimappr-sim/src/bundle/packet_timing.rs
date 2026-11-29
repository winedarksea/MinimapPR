//! Per-node `frame_timing/{node_id}.json` for a disciplined packet clock
//! (plan 4K), in the layout `minimappr/calibration/frame_timing.py` reads.
//! Each frame's `start_time_ns` is the true time of its first sample, so a
//! drifting crystal shows on the wire exactly as on a GPS-disciplined node.

use serde_json::{json, Value};

use crate::world::{Dropout, PlannedDevice};

pub const FRAME_TIMING_SCHEMA_VERSION: u32 = 1;
/// A disciplined node reports a locked GPS clock class.
pub const DISCIPLINED_TIME_QUALITY: &str = "gps_locked";

pub fn frame_timing_file_name(device_id: &str) -> String {
    format!("frame_timing/{device_id}.json")
}

/// Capture (pre-drop) sample index of bundle-WAV sample `wav_sample_index`:
/// silent dropouts removed samples the device clock still counted.
pub fn capture_sample_index(wav_sample_index: usize, dropouts: &[Dropout]) -> usize {
    let mut removed_samples = 0;
    for dropout in dropouts.iter().filter(|dropout| !dropout.reported) {
        if dropout.start_sample <= wav_sample_index + removed_samples {
            removed_samples += dropout.length_samples;
        } else {
            break;
        }
    }
    wav_sample_index + removed_samples
}

/// Frames of `frame_samples` (the last one possibly shorter) over a WAV of
/// `wav_sample_count` samples, stamped by the device's disciplined clock.
pub fn disciplined_frame_timing_table(
    device: &PlannedDevice,
    sample_rate_hz: u32,
    session_start_ns: i64,
    wav_sample_count: usize,
    frame_samples: usize,
) -> Value {
    let nominal_rate_hz = f64::from(sample_rate_hz);
    let frames: Vec<Value> = (0..wav_sample_count)
        .step_by(frame_samples)
        .enumerate()
        .map(|(frame_index, sample_offset)| {
            let capture_index = capture_sample_index(sample_offset, &device.dropouts);
            let start_time_ns = device.clock.disciplined_packet_timestamp_ns(
                capture_index as u64,
                nominal_rate_hz,
                session_start_ns,
            );
            json!({
                "sample_offset": sample_offset,
                "sample_count": frame_samples.min(wav_sample_count - sample_offset),
                // i128 -> i64: session epochs sit far inside the i64 ns range.
                "start_time_ns": start_time_ns as i64,
                "time_quality": DISCIPLINED_TIME_QUALITY,
                "sequence": frame_index + 1,
            })
        })
        .collect();
    json!({
        "schema_version": FRAME_TIMING_SCHEMA_VERSION,
        "node_id": device.device_id,
        "sample_rate_hz": sample_rate_hz,
        "frames": frames,
    })
}

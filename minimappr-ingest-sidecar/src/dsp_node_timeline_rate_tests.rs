//! Corrections applied to a real buffer, and the buffer timeline the tracker
//! measures against. Closed-loop runs are in `dsp_node_timeline_discipline_tests.rs`.

use super::*;
use minimappr_core::timeline_discipline::{TimelineCorrection, TimelineCorrectionKind};

const RATE_HZ: u32 = 16_000;
const FRAME_SAMPLES: i64 = 512;
const START_NS: i128 = 1_764_000_000_000_000_000;

fn buffer_with_frames(frame_count: i64) -> SensorStreamBuffer {
    let mut buffer = SensorStreamBuffer::new(RATE_HZ, 10.0);
    for frame in 0..frame_count {
        let start = frame * FRAME_SAMPLES;
        buffer
            .append(
                START_NS + i128::from(frame) * 32_000_000,
                &vec![frame as f32; FRAME_SAMPLES as usize],
                Some(start),
                Some(start + FRAME_SAMPLES),
            )
            .unwrap();
    }
    buffer
}

fn slew(origin_shift_ns: i128) -> TimelineCorrection {
    TimelineCorrection {
        kind: TimelineCorrectionKind::DriftSlew,
        origin_shift_ns,
    }
}

#[test]
fn shifts_after_a_fit_land_on_the_fitted_line_for_buffer_and_mapping_alike() {
    let mut buffer = buffer_with_frames(8);
    let fitted = SampleTimelineMapping {
        origin_time_ns: START_NS + 128_000_300,
        origin_sample_index: 4 * FRAME_SAMPLES,
        sample_rate_hz: RATE_HZ,
        rate_offset_ppb: -12_000,
    };
    let mut corrections = NodeTimelineCorrections::default();
    corrections.add(slew(4_000_000));
    corrections.replace_timeline(fitted);
    corrections.add(slew(-700));
    assert!(corrections.changes_timeline());
    assert_eq!(
        (
            corrections.origin_shift_ns,
            corrections.drift_slews,
            corrections.rate_fits
        ),
        (-700, 2, 1),
        "the shift before the fit is folded into it"
    );
    let expected = SampleTimelineMapping {
        origin_time_ns: fitted.origin_time_ns - 700,
        ..fitted
    };
    let previous = buffer.timeline_mapping().unwrap();
    assert_eq!(corrections.apply_to_mapping(previous), expected);
    let samples_before = buffer.window_ending_at(START_NS + 256_000_000, 0.256);
    corrections.apply_to_buffer(&mut buffer);
    assert_eq!(buffer.timeline_mapping(), Some(expected));
    assert_eq!(buffer.reanchor_count(), 0);
    assert_eq!(buffer.sample_count(), 8 * FRAME_SAMPLES as usize);
    assert!(samples_before.is_some());
}

#[test]
fn shift_only_corrections_behave_as_before_the_fit_existed() {
    let mut buffer = buffer_with_frames(4);
    let mut corrections = NodeTimelineCorrections::default();
    assert!(!corrections.changes_timeline());
    corrections.add(slew(5_500_000));
    corrections.apply_to_buffer(&mut buffer);
    assert_eq!(buffer.start_time_ns(), Some(START_NS + 5_500_000));
    assert_eq!(buffer.timeline_rate_offset_ppb(), 0);
}

#[test]
fn the_measured_timeline_is_the_buffer_line_anchored_at_the_segment() {
    let mut buffer = buffer_with_frames(6);
    let segment_start = 3 * FRAME_SAMPLES;
    let nominal = packet_time_buffer_timeline(&buffer, Some(segment_start), true).unwrap();
    // Exactly the pre-4F anchor: buffer time at the segment start, nominal rate.
    assert_eq!(
        nominal,
        SampleTimelineMapping::nominal(
            buffer.time_for_sample_index(segment_start).unwrap(),
            segment_start,
            RATE_HZ
        )
    );
    assert_eq!(packet_time_buffer_timeline(&buffer, None, true), None);
    assert_eq!(
        packet_time_buffer_timeline(&buffer, Some(segment_start), false),
        None
    );

    buffer.apply_timeline_mapping(SampleTimelineMapping {
        rate_offset_ppb: 30_000,
        ..buffer.timeline_mapping().unwrap()
    });
    let fitted = packet_time_buffer_timeline(&buffer, Some(segment_start), true).unwrap();
    assert_eq!(fitted.rate_offset_ppb, 30_000);
    assert_eq!(
        fitted.time_at_sample_index_ns(5 * FRAME_SAMPLES),
        buffer.time_for_sample_index(5 * FRAME_SAMPLES).unwrap()
    );
}

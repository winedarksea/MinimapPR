use super::*;
use minimappr_core::packet_frame_timing::ReportedClockHoldover;
use serde_json::json;

const SAMPLE_RATE_HZ: u32 = 16_000;
const FRAME_SAMPLES: usize = 160;
const FRAME_NS: i128 = 10_000_000;
const START_NS: i128 = 1_764_000_000_000_000_000;
const STEP_NS: i128 = 21_000_000;

/// Run with `--ignored --nocapture`; a full upload is about 10 packets.
#[test]
#[ignore = "measures time, asserts nothing about it"]
fn cost_of_listing_the_packets_of_one_upload() {
    let frames: Vec<PacketFrameTiming> = (0..10)
        .map(|index| PacketFrameTiming { sample_offset: index * FRAME_SAMPLES, ..two_frames()[0].clone() })
        .collect();
    let started = std::time::Instant::now();
    let mut json_bytes = 0;
    for _ in 0..1_000 {
        json_bytes = serde_json::to_string(&raw_audio_frame_packet_frames(
            &frames, 10 * FRAME_SAMPLES, SAMPLE_RATE_HZ, START_NS, false,
        ))
        .unwrap()
        .len();
    }
    println!("{json_bytes} JSON bytes, {:?} per upload", started.elapsed() / 1_000);
}

fn two_frames() -> Vec<PacketFrameTiming> {
    vec![
        PacketFrameTiming {
            sample_offset: 0,
            packet_timestamp_ns: Some(START_NS),
            time_quality: NodeTimeQuality::GpsHoldover,
            reported_clock_holdover: Some(ReportedClockHoldover::new(true, Some(34_000), Some(85_000))),
            sequence: Some(41),
            boot_session: Some(7),
            boot_id: Some(0x1234_5678),
        },
        PacketFrameTiming {
            sample_offset: FRAME_SAMPLES,
            packet_timestamp_ns: Some(START_NS + FRAME_NS + STEP_NS),
            time_quality: NodeTimeQuality::Unknown,
            reported_clock_holdover: None,
            sequence: None,
            boot_session: Some(7),
            boot_id: None,
        },
    ]
}

fn packet_frames(timed_by_receipt: bool, segment_start_ns: i128) -> serde_json::Value {
    serde_json::to_value(raw_audio_frame_packet_frames(
        &two_frames(),
        FRAME_SAMPLES + 40,
        SAMPLE_RATE_HZ,
        segment_start_ns,
        timed_by_receipt,
    ))
    .unwrap()
}

#[test]
fn every_packet_keeps_its_own_time_and_what_it_did_not_say_is_null() {
    assert_eq!(
        packet_frames(false, START_NS),
        json!([
            {"sample_offset": 0, "sample_count": 160, "start_time_ns": START_NS as u64,
             "start_time_is_packet_time": true, "time_quality": "gps_holdover", "sequence": 41,
             "holdover_active": true, "holdover_age_ms": 34_000, "predicted_clock_error_ns": 85_000,
             "boot_id": 0x1234_5678},
            {"sample_offset": 160, "sample_count": 40,
             "start_time_ns": (START_NS + FRAME_NS + STEP_NS) as u64,
             "start_time_is_packet_time": true, "time_quality": null, "sequence": null,
             "holdover_active": null, "holdover_age_ms": null, "predicted_clock_error_ns": null,
             "boot_id": null},
        ])
    );
}

#[test]
fn a_segment_timed_by_receipt_does_not_claim_packet_time() {
    let receipt_ns = START_NS + 5_000_000_000;
    let frames = packet_frames(true, receipt_ns);
    assert_eq!(frames[0]["start_time_ns"], json!(receipt_ns as u64));
    assert_eq!(frames[1]["start_time_ns"], json!((receipt_ns + FRAME_NS) as u64));
    assert_eq!(frames[1]["start_time_is_packet_time"], json!(false));
}

#[test]
fn inverted_channels_are_listed_by_index() {
    assert_eq!(inverted_channel_indices(0b1010, 4), vec![1, 3]);
    assert_eq!(inverted_channel_indices(0b1010, 2), vec![1]);
    assert!(inverted_channel_indices(0, 4).is_empty());
}

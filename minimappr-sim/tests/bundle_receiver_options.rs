//! Plan 4K bundle options: the 24-bit receiver WAV and the disciplined
//! per-node packet clock (frame timing table with per-frame drift stamps).
//! The Python side (bundle reader + replay bridge) is
//! `tests/test_sim_bundle_receiver_options.py` at the repo root.

mod common;

use std::io::Read;
use std::path::Path;

use common::{clean_scenario, ideal_receiver};
use minimappr_sim::bundle::packet_timing::capture_sample_index;
use minimappr_sim::bundle::wav::encode_pcm_wav;
use minimappr_sim::bundle::BundleCompression;
use minimappr_sim::render_bundle;
use minimappr_sim::scenario::devices::ClockConfig;
use minimappr_sim::scenario::{PacketTimestampMode, Scenario};
use minimappr_sim::world::{Dropout, DropoutCause};
use serde_json::Value;

const DRIFT_PPM: f64 = 20.0;
const CLOCK_OFFSET_S: f64 = 0.003;

fn read_entry(archive: &mut zip::ZipArchive<std::fs::File>, name: &str) -> Option<Vec<u8>> {
    let mut entry = archive.by_name(name).ok()?;
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes).unwrap();
    Some(bytes)
}

fn drifting_scene() -> Scenario {
    let mut scenario = clean_scenario(
        1.0,
        vec![
            ideal_receiver("steady", [0.0, 0.0, 1.0], ClockConfig::Disciplined),
            ideal_receiver(
                "drifting",
                [5.0, 0.0, 1.0],
                ClockConfig::Fixed {
                    offset_s: CLOCK_OFFSET_S,
                    drift_ppm: DRIFT_PPM,
                },
            ),
        ],
    );
    scenario.ambient_noise.enabled = true;
    scenario
}

fn render(scenario: &Scenario, name: &str) -> zip::ZipArchive<std::fs::File> {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    render_bundle(scenario, &out, BundleCompression::Stored).unwrap();
    zip::ZipArchive::new(std::fs::File::open(&out).unwrap()).unwrap()
}

#[test]
fn default_bundle_keeps_the_legacy_receiver_and_flat_packet_clock() {
    let scenario = drifting_scene();
    let mut archive = render(&scenario, "receiver_options_default.zip");
    let manifest: Value =
        serde_json::from_slice(&read_entry(&mut archive, "manifest.json").unwrap()).unwrap();
    for node in manifest["nodes"].as_array().unwrap() {
        assert!(node.get("audio_bits_per_sample").is_none());
        assert!(node.get("frame_timing_file").is_none());
        let wav = read_entry(&mut archive, node["audio_file"].as_str().unwrap()).unwrap();
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
    }
    assert!(read_entry(&mut archive, "frame_timing/drifting.json").is_none());
}

#[test]
fn disciplined_24_bit_bundle_stamps_each_frame_with_its_true_time() {
    let mut scenario = drifting_scene();
    scenario.bundle.receiver_bits_per_sample = 24;
    scenario.bundle.packet_timestamps = PacketTimestampMode::Disciplined;
    let frame_samples = scenario.bundle.packet_frame_samples;
    let rate = f64::from(scenario.sample_rate_hz);
    let mut archive = render(&scenario, "receiver_options_disciplined_24.zip");
    let manifest: Value =
        serde_json::from_slice(&read_entry(&mut archive, "manifest.json").unwrap()).unwrap();
    for node in manifest["nodes"].as_array().unwrap() {
        let node_id = node["node_id"].as_str().unwrap();
        assert_eq!(node["audio_bits_per_sample"], 24);
        let wav = read_entry(&mut archive, node["audio_file"].as_str().unwrap()).unwrap();
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 24);
        let channel_count = node["channel_sensor_ids"].as_array().unwrap().len();
        let wav_samples = (wav.len() - 44) / (3 * channel_count);

        let timing_file = node["frame_timing_file"].as_str().unwrap();
        let table: Value =
            serde_json::from_slice(&read_entry(&mut archive, timing_file).unwrap()).unwrap();
        assert_eq!(table["node_id"], node_id);
        let frames = table["frames"].as_array().unwrap();
        assert_eq!(frames.len(), wav_samples.div_ceil(frame_samples));
        let (offset_s, drift_ppm) = if node_id == "drifting" {
            (CLOCK_OFFSET_S, DRIFT_PPM)
        } else {
            (0.0, 0.0)
        };
        for (index, frame) in frames.iter().enumerate() {
            let sample_offset = index * frame_samples;
            assert_eq!(
                frame["sample_offset"].as_u64().unwrap() as usize,
                sample_offset
            );
            assert_eq!(frame["time_quality"], "gps_locked");
            assert_eq!(frame["sequence"].as_u64().unwrap() as usize, index + 1);
            let expected_true_s =
                offset_s + sample_offset as f64 / (rate * (1.0 + drift_ppm * 1e-6));
            let expected_ns = scenario.site.start_time_ns + (expected_true_s * 1e9).round() as i64;
            assert_eq!(
                frame["start_time_ns"].as_i64().unwrap(),
                expected_ns,
                "{node_id} frame {index}"
            );
        }
        // 20 ppm over the 1 s scene: packet time runs ~19 us behind the
        // nominal sample count, which a flat replay timeline would erase.
        let last = frames.last().unwrap();
        let nominal_ns = scenario.site.start_time_ns
            + (last["sample_offset"].as_f64().unwrap() / rate * 1e9).round() as i64;
        let drift_ns =
            last["start_time_ns"].as_i64().unwrap() - nominal_ns - (offset_s * 1e9).round() as i64;
        if node_id == "drifting" {
            assert!(
                (-20_000..=-15_000).contains(&drift_ns),
                "drift {drift_ns} ns"
            );
        } else {
            assert_eq!(drift_ns, 0);
        }
    }
}

#[test]
fn pcm24_wav_keeps_detail_below_the_16_bit_step() {
    let quiet = vec![vec![1.5e-6_f32, -3.0e-6, 0.25, -1.0]];
    let wav = encode_pcm_wav(&quiet, 48_000, 24).unwrap();
    let codes: Vec<i32> = wav[44..]
        .chunks(3)
        .map(|bytes| i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8)
        .collect();
    assert_eq!(codes, vec![13, -25, 2_097_152, -8_388_608]);
    let clipped = encode_pcm_wav(&[vec![1.0_f32]], 48_000, 24).unwrap();
    assert_eq!(
        &clipped[44..47],
        &[0xff, 0xff, 0x7f],
        "+1.0 clips to the largest code"
    );
    let wav16 = encode_pcm_wav(&quiet, 48_000, 16).unwrap();
    assert_eq!(
        &wav16[44..48],
        &[0, 0, 0, 0],
        "16-bit rounds sub-LSB audio to zero"
    );
    assert!(encode_pcm_wav(&quiet, 48_000, 20).is_err());
}

#[test]
fn silent_dropouts_keep_the_capture_clock_counting() {
    let dropouts = [
        Dropout {
            start_sample: 100,
            length_samples: 50,
            reported: false,
            cause: DropoutCause::SampleDrop,
        },
        Dropout {
            start_sample: 300,
            length_samples: 20,
            reported: true,
            cause: DropoutCause::SampleDrop,
        },
        Dropout {
            start_sample: 400,
            length_samples: 10,
            reported: false,
            cause: DropoutCause::ThermalStall,
        },
    ];
    assert_eq!(capture_sample_index(99, &dropouts), 99);
    // WAV sample 100 is capture sample 150 (50 removed).
    assert_eq!(capture_sample_index(100, &dropouts), 150);
    // Reported dropouts stay in the WAV (zero-filled), so only silent ones shift.
    assert_eq!(capture_sample_index(349, &dropouts), 399);
    assert_eq!(capture_sample_index(350, &dropouts), 410);
}

#[test]
fn invalid_receiver_word_size_is_rejected() {
    let mut scenario = drifting_scene();
    scenario.bundle.receiver_bits_per_sample = 20;
    assert!(scenario.validate().is_err());
}

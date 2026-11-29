use super::*;

const SAMPLE_RATE_HZ: u32 = 16_000;
const SAMPLE_COUNT: usize = 4_000;

fn tetra_positions() -> Vec<[f64; 3]> {
    vec![[0.025, 0.025, 0.025], [0.025, -0.025, -0.025], [-0.025, 0.025, -0.025], [-0.025, -0.025, 0.025]]
}

fn parameters() -> ObjectExtractionParameters {
    ObjectExtractionParameters {
        stft_size: 256,
        stft_hop: 64,
        diagonal_loading_trace_relative: 1e-3,
        leak_robust_enabled: false,
        max_nulls: 3,
        postfilter_floor_db: -15.0,
        activity_fade_ms: 20.0,
        frames_per_block: 32,
        min_target_silent_frames: 8,
        target_activity_guard_ms: 10.0,
        min_null_angular_separation_deg: 5.0,
        explicit_null_min_frequency_hz: 300.0,
        postfilter_power_smoothing_ms: 15.0,
        speed_of_sound_mps: 343.0,
    }
}

fn write_f32(path: &Path, values: impl Iterator<Item = f32>) {
    let bytes: Vec<u8> = values.flat_map(f32::to_le_bytes).collect();
    std::fs::write(path, bytes).unwrap();
}

fn write_f64(path: &Path, values: impl Iterator<Item = f64>) {
    let bytes: Vec<u8> = values.flat_map(f64::to_le_bytes).collect();
    std::fs::write(path, bytes).unwrap();
}

fn file_request(directory: &Path) -> ObjectExtractionFileRequest {
    let frame_count = frame_count_for(&parameters(), SAMPLE_COUNT);
    write_f32(
        &directory.join("input.f32le"),
        (0..4 * SAMPLE_COUNT).map(|index| ((index as f32) * 0.013).sin() * 0.1),
    );
    write_f64(
        &directory.join("positions.f64le"),
        (0..frame_count).flat_map(|_| [3.0, 0.0, 0.0]).chain((0..frame_count).flat_map(|_| [0.0, 3.0, 0.0])),
    );
    ObjectExtractionFileRequest {
        input_signals_path: directory.join("input.f32le"),
        source_positions_path: directory.join("positions.f64le"),
        output_stems_path: directory.join("stems.f32le"),
        output_residual_path: directory.join("residual.f32le"),
        channel_count: 4,
        sample_count: SAMPLE_COUNT,
        sample_rate_hz: SAMPLE_RATE_HZ,
        microphone_positions_m: tetra_positions(),
        sources: vec![
            ObjectExtractionSourceWire { source_id: "a".into(), sample_spans: vec![[0, 2_000]] },
            ObjectExtractionSourceWire { source_id: "b".into(), sample_spans: vec![[1_500, 4_000]] },
        ],
        parameters: parameters(),
    }
}

#[test]
fn extraction_writes_stems_residual_and_reports_each_source() {
    let directory = tempfile::tempdir().unwrap();
    let body = run_extraction(file_request(directory.path())).unwrap();
    let stems = body["report"]["stems"].as_array().unwrap();
    assert_eq!(stems.len(), 2);
    assert_eq!(stems[0]["source_id"], "a");
    assert_eq!(std::fs::metadata(directory.path().join("stems.f32le")).unwrap().len(), (2 * SAMPLE_COUNT * 4) as u64);
    assert_eq!(std::fs::metadata(directory.path().join("residual.f32le")).unwrap().len(), (4 * SAMPLE_COUNT * 4) as u64);
}

#[test]
fn truncated_signal_file_is_a_bad_request() {
    let directory = tempfile::tempdir().unwrap();
    let request = file_request(directory.path());
    std::fs::write(&request.input_signals_path, [0u8; 12]).unwrap();
    match run_extraction(request) {
        Err(EndpointError::BadRequest(detail)) => assert!(detail.contains("does not hold")),
        other => panic!("expected BadRequest, got {other:?}"),
    }
}

#[test]
fn channel_count_mismatch_is_reported_by_the_core() {
    let directory = tempfile::tempdir().unwrap();
    let mut request = file_request(directory.path());
    request.microphone_positions_m.pop();
    assert!(matches!(run_extraction(request), Err(EndpointError::BadRequest(_))));
}

#[test]
fn non_loopback_or_unknown_peer_is_forbidden() {
    let lan_peer: SocketAddr = "192.168.1.20:5555".parse().unwrap();
    let loopback_peer: SocketAddr = "127.0.0.1:5555".parse().unwrap();
    assert!(matches!(require_loopback_peer(Some(lan_peer)), Err(EndpointError::Forbidden(_))));
    assert!(matches!(require_loopback_peer(None), Err(EndpointError::Forbidden(_))));
    assert!(require_loopback_peer(Some(loopback_peer)).is_ok());
}

#[test]
fn non_regular_input_file_is_refused_before_reading() {
    let directory = tempfile::tempdir().unwrap();
    let result = read_exact_little_endian(directory.path(), 4, FLOAT32_BYTES);
    assert!(matches!(result, Err(EndpointError::BadRequest(detail)) if detail.contains("not a regular file")));
}

#[test]
fn overflowing_array_size_is_a_bad_request() {
    assert!(matches!(checked_array_len(usize::MAX, 2), Err(EndpointError::BadRequest(_))));
}

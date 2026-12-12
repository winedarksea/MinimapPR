//! A payload rejected with 503 after admission (raw manifest channel full)
//! must not advance the firmware sequence high-water mark, so its frames
//! surface as a gap (packet loss) at the next admitted payload; a successful
//! retry later credits it back (`sequence_gap_recovered_count`).

use super::*;

const BINARY_ENDPOINT: &str = "/api/v1/ingest/binary";
const BOOT_SESSION: u32 = 7;
const SAMPLES_PER_FRAME: u32 = 4;
const SAMPLE_RATE_HZ: u32 = 16_000;
const GPS_LOCKED_WIRE_CODE: u8 = 0;
const POINT_NODE_TYPE_CODE: u8 = 0;

fn push_string(payload: &mut Vec<u8>, value: &str) {
    payload.push(u8::try_from(value.len()).unwrap());
    payload.extend_from_slice(value.as_bytes());
}

/// Minimal one-frame, one-channel MMB2 upload carrying firmware `sequence`.
fn mmb2_single_frame_upload(node_id: &str, sequence: u64) -> Vec<u8> {
    let mut payload = b"MMB2".to_vec();
    payload.extend_from_slice(&[2, 1]);
    payload.extend_from_slice(&1_u16.to_le_bytes());
    push_string(&mut payload, node_id);
    payload.extend_from_slice(&[POINT_NODE_TYPE_CODE, 0]);
    payload.push(1);
    payload.extend_from_slice(&[0_u8; 12]);
    payload.push(1);
    for text in ["audio", "test-hardware", "test-firmware", "fix_3d", "gps_nmea_uart"] {
        push_string(&mut payload, text);
    }
    payload.extend_from_slice(&BOOT_SESSION.to_le_bytes());
    let start_sample_index = sequence * u64::from(SAMPLES_PER_FRAME);
    let start_time_ns = 1_764_000_000_000_000_000_u64 + sequence * 250_000;
    payload.extend_from_slice(&start_time_ns.to_le_bytes());
    payload.extend_from_slice(&(start_time_ns + 250_000).to_le_bytes());
    payload.extend_from_slice(&start_sample_index.to_le_bytes());
    payload.extend_from_slice(&(start_sample_index + u64::from(SAMPLES_PER_FRAME)).to_le_bytes());
    payload.extend_from_slice(&SAMPLE_RATE_HZ.to_le_bytes());
    payload.push(1);
    payload.extend_from_slice(&sequence.to_le_bytes());
    payload.extend_from_slice(&start_time_ns.to_le_bytes());
    payload.extend_from_slice(&(start_time_ns + 250_000).to_le_bytes());
    // time quality, no timing diagnostics, no environment.
    payload.extend_from_slice(&[GPS_LOCKED_WIRE_CODE, 0, 0]);
    payload.extend_from_slice(&SAMPLES_PER_FRAME.to_le_bytes());
    payload.extend_from_slice(&[0_u8; 2 * SAMPLES_PER_FRAME as usize]);
    payload
}

async fn enqueue(backend: &IngestBackend, sequence: u64) -> BoxedResult<EnqueueOutcome> {
    backend
        .enqueue(
            usize::MAX,
            BINARY_ENDPOINT,
            HeaderMap::new(),
            Body::from(mmb2_single_frame_upload("node-seq", sequence)),
        )
        .await
}

#[tokio::test]
async fn a_payload_rejected_for_a_full_channel_counts_as_a_sequence_gap() {
    let tmp = tempfile::tempdir().unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let config = JournalRuntimeConfig {
        total_journal_budget_bytes: 268_435_456,
        admission_reserve_bytes: 16_777_216,
        enforce_tmpfs: false,
        memory_only_live_path: false,
        derived_cache_budget_bytes: 67_108_864,
        derived_cache_admission_reserve_bytes: 8_388_608,
        raw_manifest_channel_capacity: 1,
        raw_manifest_queue_backpressure: Some(Arc::new(RawManifestQueueBackpressure::new(
            1_048_576,
        ))),
        raw_manifest_tx: Some(tx),
        sequence_tracker_idle_evict_seconds: DEFAULT_SEQUENCE_TRACKER_IDLE_EVICT_SECONDS,
    };
    let backend = IngestBackend::open(
        tmp.path().join("store"),
        IngestStorageMode::Journal,
        usize::MAX as u64,
        config,
    )
    .await
    .unwrap();

    enqueue(&backend, 1).await.unwrap();
    let rejected = enqueue(&backend, 2)
        .await
        .expect_err("the full channel rejects sequence 2");
    assert!(rejected.downcast_ref::<RawManifestChannelFullError>().is_some());
    rx.recv().await.expect("sequence 1 was queued");
    enqueue(&backend, 3).await.unwrap();

    let health = backend.health().await.unwrap();
    assert_eq!(
        health.sequence_gaps.total_gap_count, 1,
        "the rejected sequence 2 is lost"
    );
    assert_eq!(health.sequence_gaps.sequence_gap_recovered_count, 0);

    // The node retries sequence 2: no longer lost.
    rx.recv().await.expect("sequence 3 was queued");
    enqueue(&backend, 2).await.unwrap();
    let health = backend.health().await.unwrap();
    assert_eq!(health.sequence_gaps.total_gap_count, 1);
    assert_eq!(health.sequence_gaps.sequence_gap_recovered_count, 1);
}

//! An upload whose packet times do not fit the database is published with its
//! receipt time and a free-running clock (Python: `unusable_packet_time.py`).

use super::*;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};

/// Sent by a node that took a date in 1968 from a bad NTP reply.
const UNUSABLE_TIME_NS: u64 = 18_385_255_305_990_712_087;
const USABLE_TIME_NS: u64 = 1_764_000_000_000_000_000;
const BINARY_ENDPOINT: &str = "/api/v1/ingest/binary";
const STORE_FORWARD_ENDPOINT: &str = "/api/v1/ingest/store-forward";
const SAMPLES_PER_FRAME: u32 = 16;
const SAMPLE_RATE_HZ: u32 = 16_000;
const FRAME_DURATION_NS: u64 = 1_000_000;
const NTP_DISCIPLINED_WIRE_CODE: u8 = 2;

fn push_string(payload: &mut Vec<u8>, value: &str) {
    payload.push(u8::try_from(value.len()).unwrap());
    payload.extend_from_slice(value.as_bytes());
}

/// One-channel MMB3 upload of sample-contiguous frames without sections.
fn mmb3_upload(frame_start_times_ns: &[u64]) -> Vec<u8> {
    let mut payload = b"MMB3".to_vec();
    payload.extend_from_slice(&[3, 1]);
    payload.extend_from_slice(&u16::try_from(frame_start_times_ns.len()).unwrap().to_le_bytes());
    push_string(&mut payload, "bad-clock-node");
    payload.extend_from_slice(&[0, 0, 1]);
    payload.extend_from_slice(&[0_u8; 12]);
    payload.push(1);
    for text in ["audio", "test-hardware", "test-firmware", "", ""] {
        push_string(&mut payload, text);
    }
    payload.extend_from_slice(&7_u32.to_le_bytes());
    for (frame_index, start_time_ns) in frame_start_times_ns.iter().enumerate() {
        let start_sample_index = frame_index as u64 * u64::from(SAMPLES_PER_FRAME);
        let end_time_ns = start_time_ns + FRAME_DURATION_NS;
        for value in [
            *start_time_ns,
            end_time_ns,
            start_sample_index,
            start_sample_index + u64::from(SAMPLES_PER_FRAME),
        ] {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload.extend_from_slice(&SAMPLE_RATE_HZ.to_le_bytes());
        payload.extend_from_slice(&[1, 0]);
        for value in [frame_index as u64 + 1, *start_time_ns, end_time_ns] {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload.push(NTP_DISCIPLINED_WIRE_CODE);
        payload.extend_from_slice(&SAMPLES_PER_FRAME.to_le_bytes());
        payload.extend_from_slice(&0_u16.to_le_bytes());
        payload.extend_from_slice(&vec![0_u8; SAMPLES_PER_FRAME as usize * 2]);
    }
    payload
}

fn store_forward_upload(start_time_ns: u64) -> Vec<u8> {
    let end_time_ns = start_time_ns + FRAME_DURATION_NS;
    serde_json::json!({
        "node": {"id": "bad-clock-node", "sensor_offsets_m": [[0.0, 0.0, 0.0]], "metadata": {}},
        "buffered_frames": [{"frame": {
            "start_time_ns": start_time_ns, "utc_start_ns": start_time_ns, "utc_end_ns": end_time_ns,
            "toa_ns": start_time_ns, "tor_ns": end_time_ns,
            "start_sample_index": 0, "end_sample_index": SAMPLES_PER_FRAME,
            "samples_per_channel": SAMPLES_PER_FRAME,
            "sample_rate_hz": SAMPLE_RATE_HZ, "channels": 1, "encoding": "pcm16le",
            "samples_b64": BASE64_STANDARD.encode(vec![0_u8; SAMPLES_PER_FRAME as usize * 2]),
            "time_quality": "ntp_disciplined"
        }}]
    })
    .to_string()
    .into_bytes()
}

async fn published_manifest(endpoint: &'static str, upload: Vec<u8>) -> DspManifest {
    let storage = tempfile::tempdir().unwrap();
    let (raw_manifest_tx, mut raw_manifest_rx) = mpsc::channel(1);
    let backend = IngestBackend::open(
        storage.path().join("store"),
        IngestStorageMode::Journal,
        u64::MAX,
        JournalRuntimeConfig {
            raw_manifest_tx: Some(raw_manifest_tx),
            ..super::tests::test_journal_runtime_config()
        },
    )
    .await
    .unwrap();
    backend
        .enqueue(usize::MAX, endpoint, HeaderMap::new(), Body::from(upload))
        .await
        .unwrap();
    raw_manifest_rx.try_recv().unwrap().into_manifest()
}

fn assert_published_with_receipt_time(manifest: &DspManifest, frame_count: u64) {
    let handle = &manifest.source_handles[0];
    let received_ns = u64::try_from(handle.received_ns.unwrap()).unwrap();
    let start_ns = received_ns - frame_count * FRAME_DURATION_NS;
    assert_eq!(handle.toa_ns, Some(start_ns));
    assert_eq!(handle.tor_ns, None);
    assert_eq!(manifest.created_ns, u128::from(start_ns));
    let node_context = manifest.node_context.as_ref().unwrap();
    assert_eq!(node_context["toa_ns"], start_ns);
    assert_eq!(node_context["time_quality"], "free_running");
}

#[tokio::test]
async fn an_upload_with_unusable_times_is_published_with_its_receipt_time() {
    let frame_times_ns = [UNUSABLE_TIME_NS, UNUSABLE_TIME_NS + FRAME_DURATION_NS];
    let manifest = published_manifest(BINARY_ENDPOINT, mmb3_upload(&frame_times_ns)).await;
    assert_published_with_receipt_time(&manifest, 2);
    // Python shows these next to the node: they must not claim a good clock.
    let diagnostics = &manifest.node_context.as_ref().unwrap()["timing_diagnostics"];
    assert_eq!(diagnostics["time_quality"], "free_running");

    let manifest =
        published_manifest(STORE_FORWARD_ENDPOINT, store_forward_upload(UNUSABLE_TIME_NS)).await;
    assert_published_with_receipt_time(&manifest, 1);
}

#[tokio::test]
async fn a_clock_that_fails_inside_an_upload_keeps_the_first_frames_time() {
    let upload = mmb3_upload(&[USABLE_TIME_NS, UNUSABLE_TIME_NS]);
    let manifest = published_manifest(BINARY_ENDPOINT, upload).await;
    assert_eq!(manifest.source_handles[0].toa_ns, Some(USABLE_TIME_NS));
    assert_eq!(
        manifest.node_context.as_ref().unwrap()["time_quality"],
        "free_running"
    );
}

#[tokio::test]
async fn a_usable_packet_time_is_published_as_sent() {
    let upload = store_forward_upload(USABLE_TIME_NS);
    let manifest = published_manifest(STORE_FORWARD_ENDPOINT, upload).await;
    let handle = &manifest.source_handles[0];
    assert_eq!(handle.toa_ns, Some(USABLE_TIME_NS));
    assert_eq!(handle.tor_ns, Some(USABLE_TIME_NS + FRAME_DURATION_NS));
    assert_eq!(
        manifest.node_context.as_ref().unwrap()["time_quality"],
        "ntp_disciplined"
    );
}

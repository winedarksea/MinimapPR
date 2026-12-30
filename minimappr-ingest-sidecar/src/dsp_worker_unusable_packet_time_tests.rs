//! A node whose packet times do not fit the database is heard and timed by
//! receipt, and joins no cross-node pair until its clock is right again.

use super::dsp_worker_clock_evidence_tests::replace_raw_payload;
use super::dsp_worker_coverage_race_tests::{
    race_config, RaceHarness, FRAME_DURATION_NS, NODE_A, NODE_B,
};
use super::dsp_worker_solve_manifest_inspection::{
    attempted_localization_results, cross_node_pair_count, solve_provenance,
};
use super::dsp_worker_tests::drain_published_manifests;
use super::*;

/// Sent by a node that took a date in 1968 from a bad NTP reply.
const UNUSABLE_TIME_NS: u64 = 18_385_255_305_990_712_087;
const FRAME_COUNT: usize = 40;

/// Sets the frame's packet time and claimed clock, and when it was received.
fn retime_frame(manifest: &mut DspManifest, packet_time_ns: u64, received_ns: u64) {
    let raw_payload = manifest.raw_payload.as_ref().expect("in-memory payload");
    let mut payload: serde_json::Value = serde_json::from_slice(raw_payload).unwrap();
    let frame = &mut payload["buffered_frames"][0]["frame"];
    frame["start_time_ns"] = packet_time_ns.into();
    frame["utc_start_ns"] = packet_time_ns.into();
    frame["utc_end_ns"] = (packet_time_ns + FRAME_DURATION_NS).into();
    frame["time_quality"] = "ntp_disciplined".into();
    replace_raw_payload(manifest, serde_json::to_vec(&payload).unwrap());
    manifest.source_handles[0].received_ns = Some(u128::from(received_ns));
    manifest.source_handles[0].tor_ns = None;
}

#[tokio::test]
async fn a_node_with_unusable_packet_times_is_timed_by_receipt_without_cross_node_pairs() {
    let mut harness = RaceHarness::new(race_config(true)).await;
    let stream_start_ns = system_now_ns() as u64;
    for frame_index in 0..FRAME_COUNT {
        harness.advance_clock_ms(FRAME_DURATION_NS / 1_000_000);
        let elapsed_ns = frame_index as u64 * FRAME_DURATION_NS;
        let capture_ns = stream_start_ns + elapsed_ns;
        let received_ns = capture_ns + FRAME_DURATION_NS;
        for (node_id, packet_time_ns) in
            [(NODE_A, capture_ns), (NODE_B, UNUSABLE_TIME_NS + elapsed_ns)]
        {
            let mut manifest = harness.cluster_frame_manifest(node_id, frame_index).await;
            retime_frame(&mut manifest, packet_time_ns, received_ns);
            harness.deliver_manifest(manifest).await;
        }
    }
    assert!(harness.node_clock_assessment(NODE_B).cross_node_clock_untrusted);
    assert!(!harness.node_clock_assessment(NODE_A).cross_node_clock_untrusted);

    let published = drain_published_manifests(&mut harness.events);
    let raw_frame_start_times_ns: Vec<u64> = published
        .iter()
        .filter(|manifest| manifest.source_handles[0].stream_key.starts_with(NODE_B))
        .filter_map(|manifest| manifest.raw_audio_frame.as_ref()?["start_time_ns"].as_u64())
        .collect();
    let receipt_placed_times_ns: Vec<u64> = (0..FRAME_COUNT as u64)
        .map(|frame_index| stream_start_ns + frame_index * FRAME_DURATION_NS)
        .collect();
    assert_eq!(raw_frame_start_times_ns, receipt_placed_times_ns);

    let mut solves_with_both_nodes_active = 0;
    for manifest in attempted_localization_results(&published) {
        assert_eq!(cross_node_pair_count(manifest), 0);
        let provenance = solve_provenance(manifest);
        let active_on = |node_id: &str| {
            provenance
                .active_sensor_indices
                .iter()
                .any(|index| provenance.sensors[*index].node_id == node_id)
        };
        solves_with_both_nodes_active += usize::from(active_on(NODE_A) && active_on(NODE_B));
    }
    assert!(solves_with_both_nodes_active > 0, "node b is still heard");

    let capture_ns = stream_start_ns + FRAME_COUNT as u64 * FRAME_DURATION_NS;
    let mut manifest = harness.cluster_frame_manifest(NODE_B, FRAME_COUNT).await;
    retime_frame(&mut manifest, capture_ns, capture_ns + FRAME_DURATION_NS);
    harness.deliver_manifest(manifest).await;
    assert!(!harness.node_clock_assessment(NODE_B).cross_node_clock_untrusted);
}

/// A node that starts on a bad clock has its buffer placed by receipt. Its
/// first usable time must move that buffer: cross-node TDOA is packet time
/// only, and a delay under the residual limit would pass unnoticed.
#[tokio::test]
async fn the_first_usable_packet_time_moves_a_receipt_placed_buffer_onto_it() {
    const BAD_FRAME_COUNT: usize = 10;
    for receipt_delay_ns in [4_000_000, 50_000_000] {
        let mut harness = RaceHarness::new(race_config(true)).await;
        let stream_start_ns = system_now_ns() as u64;
        for frame_index in 0..BAD_FRAME_COUNT + 3 {
            let elapsed_ns = frame_index as u64 * FRAME_DURATION_NS;
            let capture_ns = stream_start_ns + elapsed_ns;
            let clock_is_right = frame_index >= BAD_FRAME_COUNT;
            let packet_time_ns = if clock_is_right {
                capture_ns
            } else {
                UNUSABLE_TIME_NS + elapsed_ns
            };
            let received_ns = capture_ns + FRAME_DURATION_NS + receipt_delay_ns;
            let mut manifest = harness.cluster_frame_manifest(NODE_B, frame_index).await;
            retime_frame(&mut manifest, packet_time_ns, received_ns);
            harness.deliver_manifest(manifest).await;
            let assessment = harness.node_clock_assessment(NODE_B);
            assert_eq!(assessment.cross_node_clock_untrusted, !clock_is_right);
            if clock_is_right {
                assert_eq!(assessment.timeline_residual_seconds, Some(0.0));
            }
        }
    }
}

/// A lost packet splits an upload in two segments; only the last one ended at
/// the receipt.
#[tokio::test]
async fn segments_of_one_receipt_timed_upload_keep_their_spacing() {
    let mut harness = RaceHarness::new(race_config(true)).await;
    let received_ns = system_now_ns() as u64;
    let mut manifest = harness.cluster_frame_manifest(NODE_B, 0).await;
    let after_lost_frame = harness.cluster_frame_manifest(NODE_B, 2).await;
    let payload_of = |manifest: &DspManifest| -> serde_json::Value {
        serde_json::from_slice(manifest.raw_payload.as_ref().expect("in-memory payload")).unwrap()
    };
    let mut payload = payload_of(&manifest);
    let later = payload_of(&after_lost_frame)["buffered_frames"][0].clone();
    let buffered = payload["buffered_frames"].as_array_mut().unwrap();
    buffered.push(later);
    for frame in buffered {
        for field in ["start_time_ns", "utc_start_ns", "utc_end_ns"] {
            frame["frame"][field] = UNUSABLE_TIME_NS.into();
        }
    }
    replace_raw_payload(&mut manifest, serde_json::to_vec(&payload).unwrap());
    manifest.source_handles[0].received_ns = Some(u128::from(received_ns));
    manifest.source_handles[0].tor_ns = None;
    harness.deliver_manifest(manifest).await;

    let start_times_ns: Vec<u64> = drain_published_manifests(&mut harness.events)
        .iter()
        .filter_map(|manifest| manifest.raw_audio_frame.as_ref()?["start_time_ns"].as_u64())
        .collect();
    assert_eq!(
        start_times_ns,
        [
            received_ns - 3 * FRAME_DURATION_NS,
            received_ns - FRAME_DURATION_NS
        ]
    );
}

/// A node that booted without GPS or NTP sends zero for every time.
#[tokio::test]
async fn a_node_whose_clock_was_never_set_is_untrusted_across_nodes() {
    let mut harness = RaceHarness::new(race_config(true)).await;
    for frame_index in 0..FRAME_COUNT {
        harness.advance_clock_ms(FRAME_DURATION_NS / 1_000_000);
        for node_id in [NODE_A, NODE_B] {
            let mut manifest = harness.cluster_frame_manifest(node_id, frame_index).await;
            if node_id == NODE_B {
                let raw_payload = manifest.raw_payload.as_ref().expect("in-memory payload");
                let mut payload: serde_json::Value = serde_json::from_slice(raw_payload).unwrap();
                let frame = &mut payload["buffered_frames"][0]["frame"];
                for key in ["start_time_ns", "utc_start_ns", "utc_end_ns", "toa_ns", "tor_ns"] {
                    frame[key] = 0.into();
                }
                replace_raw_payload(&mut manifest, serde_json::to_vec(&payload).unwrap());
                manifest.source_handles[0].toa_ns = Some(0);
                manifest.source_handles[0].tor_ns = Some(0);
            }
            harness.deliver_manifest(manifest).await;
        }
    }
    assert!(harness.node_clock_assessment(NODE_B).cross_node_clock_untrusted);
    assert!(!harness.node_clock_assessment(NODE_A).cross_node_clock_untrusted);
}

//! Logged reference times keep the island and clock epoch they were logged
//! under, so a re-referenced or foreign-island phone does not mistime them.

use minimappr_core::mesh::event_log::SessionEventLog;
use minimappr_core::protocol::detection_messages::{CallMembership, CoupleBearingRecord, DetectionEvent};
use minimappr_core::protocol::wire_codes::SpeciesScore;
use minimappr_core::protocol::session_messages::{ClockModel, NodeClockEstimate};
use minimappr_core::protocol::{FieldMessage, NodeId};

use super::SessionPictureBuilder;

const HOST_TERM: u32 = 1;
const ISLAND: u32 = 7;
const OTHER_ISLAND: u32 = 8;
const REFERENCE: NodeId = NodeId(1);
const JOINER: NodeId = NodeId(2);

fn clock_model(island_id: u32, clock_epoch: u32) -> FieldMessage {
    FieldMessage::ClockModel(ClockModel {
        island_id,
        clock_epoch,
        reference_node_id: REFERENCE,
        node_clocks: vec![NodeClockEstimate {
            node_id: JOINER,
            anchor_node_sample_index: 0,
            offset_samples: 480.0,
            rate_offset_ppm: 0.0,
            offset_standard_deviation_samples: 1.0,
        }],
    })
}

fn couple_bearing(call_id: u64) -> FieldMessage {
    FieldMessage::CoupleBearing(CoupleBearingRecord {
        call_id,
        island_id: ISLAND,
        node_a: REFERENCE,
        node_b: JOINER,
        centre_reference_s: 12.5,
        tdoa_s: 1e-3,
        tdoa_sigma_s: 1e-4,
        baseline_m: 1.5,
        baseline_sigma_m: 0.02,
        cone_angle_rad: 1.0,
        cone_sigma_rad: 0.05,
        nearer_node: Some(JOINER),
        contributing_onset_frames: 3,
        species_belief: Vec::new(),
        bird_entity_id: None,
        call_onset_reference_time_ns: None,
        first_detected_onset_offset_s: None,
    })
}

fn builder_from(records: &[FieldMessage]) -> SessionPictureBuilder {
    let mut log = SessionEventLog::from_mirror(&[]);
    for record in records {
        log.append(HOST_TERM, record).expect("logged");
    }
    let mut builder = SessionPictureBuilder::default();
    builder.absorb(log.entries());
    builder
}

#[test]
fn a_couple_bearing_keeps_the_epoch_it_was_logged_under() {
    let builder = builder_from(&[clock_model(ISLAND, 3), couple_bearing(1), clock_model(ISLAND, 4), couple_bearing(2)]);
    let epochs: Vec<Option<u32>> = builder.couple_bearings.iter().map(|(_, _, epoch)| *epoch).collect();
    assert_eq!(epochs, vec![Some(3), Some(4)]);
    let joiner_clock = &builder.clocks[&JOINER];
    assert!(!joiner_clock.holds_logged_frame(ISLAND, Some(3)), "re-referenced since: no session time");
    assert!(joiner_clock.holds_logged_frame(ISLAND, Some(4)));
    assert!(!joiner_clock.holds_logged_frame(OTHER_ISLAND, Some(4)), "another island's reference clock");
}

#[test]
fn a_bearing_logged_before_any_clock_model_has_no_frame() {
    let builder = builder_from(&[couple_bearing(1), clock_model(ISLAND, 1)]);
    let (_, _, epoch) = builder.couple_bearings[0];
    assert_eq!(epoch, None);
    assert!(!builder.clocks[&JOINER].holds_logged_frame(ISLAND, epoch));
}

#[test]
fn a_phone_in_another_island_does_not_convert_this_islands_times() {
    let builder = builder_from(&[clock_model(OTHER_ISLAND, 2), couple_bearing(1)]);
    let (_, record, epoch) = &builder.couple_bearings[0];
    assert_eq!(*epoch, None, "no clock model for the record's island yet");
    assert!(!builder.clocks[&JOINER].holds_logged_frame(record.island_id, *epoch));
}

fn detection(node_id: NodeId, local_sequence: u64, label_id: u32, score: f32) -> FieldMessage {
    FieldMessage::DetectionEvent(DetectionEvent {
        node_id,
        local_sequence,
        window_first_device_sample_index: 0,
        window_sample_count: 144_000,
        classifier_model_id: 3,
        species_scores: vec![SpeciesScore { label_id, score }],
        stage1_contrast_db: 10.0,
        stage1_active_band: None,
        anchor_onset_device_sample_index: Some(24_000),
        onset_device_sample_indices: Some(vec![24_000]),
    })
}

fn membership(call_id: u64, node_id: NodeId, local_sequence: u64, anchor_ns: i64, label_id: u32, localizable: bool) -> FieldMessage {
    FieldMessage::CallMembership(CallMembership {
        call_id,
        island_id: Some(ISLAND),
        anchor_reference_time_ns: Some(anchor_ns),
        member_node_id: node_id,
        member_local_sequence: local_sequence,
        top_label_id: Some(label_id),
        localizable,
    })
}

/// Memberships fold into one call per call id: phones heard, window count,
/// earliest onset, best label, and localizable once any member was.
#[test]
fn call_memberships_fold_into_calls_and_tag_their_detections() {
    let records = [
        clock_model(ISLAND, 1),
        detection(JOINER, 1, 811, 0.3),
        membership(5, JOINER, 1, 20_002_000_000, 811, false),
        detection(REFERENCE, 1, 811, 0.8),
        membership(5, REFERENCE, 1, 20_000_000_000, 811, true),
        detection(REFERENCE, 2, 811, 0.7),
        membership(5, REFERENCE, 2, 20_000_000_000, 811, true),
        detection(REFERENCE, 3, 17, 0.6),
        membership(6, REFERENCE, 3, 21_600_000_000, 17, true),
    ];
    let builder = builder_from(&records);
    let calls: Vec<_> = builder.calls.iter().collect();
    assert_eq!(calls.len(), 2);
    let first = calls[0];
    assert_eq!(first.call_id, 5);
    assert_eq!(first.heard_by.iter().copied().collect::<Vec<_>>(), vec![REFERENCE.0, JOINER.0]);
    assert_eq!(first.detection_count, 3);
    assert_eq!(first.onset_reference_s, Some(20.0), "earliest member anchor");
    assert_eq!(first.onset_logged_epoch, Some(1));
    assert_eq!((first.label_id, first.best_score), (Some(811), Some(0.8)));
    assert!(first.localizable, "promoted by the strong member");
    let call_ids: Vec<Option<u64>> = builder.detections.iter().map(|entry| entry.call_id).collect();
    assert_eq!(call_ids, vec![Some(5), Some(5), Some(5), Some(6)]);
}

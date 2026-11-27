//! Logged reference times keep the island and clock epoch they were logged
//! under, so a re-referenced or foreign-island phone does not mistime them.

use minimappr_core::mesh::event_log::SessionEventLog;
use minimappr_core::protocol::detection_messages::CoupleBearingRecord;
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

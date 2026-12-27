//! Logged reference times keep the island and clock epoch they were logged
//! under, so a re-referenced or foreign-island phone does not mistime them.

use minimappr_core::mesh::event_log::SessionEventLog;
use minimappr_core::protocol::detection_messages::{BirdEntityUpdate, CallMembership, CoupleBearingRecord, DetectionEvent, EntityCallSource};
use minimappr_core::protocol::wire_codes::{BirdEntityState, SpeciesScore};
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
        fitted_session_ms: 0,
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

pub(super) fn detection(node_id: NodeId, local_sequence: u64, label_id: u32, score: f32) -> FieldMessage {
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
        regionally_unlikely_in: None,
    })
}

pub(super) fn membership(call_id: u64, node_id: NodeId, local_sequence: u64, anchor_ns: i64, label_id: u32, localizable: bool) -> FieldMessage {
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
    let headline = first.headline_label().expect("labelled");
    assert_eq!((headline.label_id, headline.best_score), (811, Some(0.8)));
    assert!(first.localizable, "promoted by the strong member");
    let call_ids: Vec<Option<u64>> = builder.detections.iter().map(|entry| entry.call_id).collect();
    assert_eq!(call_ids, vec![Some(5), Some(5), Some(5), Some(6)]);
}

/// A detection reported by `classifier_model_id` (its label in that model's space).
fn detection_from_model(node_id: NodeId, local_sequence: u64, classifier_model_id: u16, label_id: u32, score: f32) -> FieldMessage {
    let FieldMessage::DetectionEvent(event) = detection(node_id, local_sequence, label_id, score) else { unreachable!() };
    FieldMessage::DetectionEvent(DetectionEvent { classifier_model_id, ..event })
}

/// A bird and a drone in one window: both labels stay on the call, the
/// drone head's and YAMNet's higher raw scores displace no BirdNET label,
/// and the headline is BirdNET's by precedence, not by score.
#[test]
fn a_call_keeps_a_best_label_per_model_family() {
    const DRONE_LABEL: u32 = (2 << 24) | 1;
    const YAMNET_BIRD_LABEL: u32 = (1 << 24) | 106;
    let records = [
        clock_model(ISLAND, 1),
        detection(REFERENCE, 1, 811, 0.55),
        membership(5, REFERENCE, 1, 20_000_000_000, 811, true),
        detection_from_model(REFERENCE, 2, 5, DRONE_LABEL, 0.9),
        membership(5, REFERENCE, 2, 20_000_000_000, DRONE_LABEL, true),
        detection_from_model(REFERENCE, 3, 4, YAMNET_BIRD_LABEL, 0.95),
        membership(5, REFERENCE, 3, 20_000_000_000, YAMNET_BIRD_LABEL, true),
        detection(JOINER, 1, 17, 0.7),
        membership(5, JOINER, 1, 20_001_000_000, 17, true),
    ];
    let builder = builder_from(&records);
    let call = &builder.calls[0];
    let families: Vec<(u16, u32, Option<f32>)> =
        call.best_label_per_model_family.iter().map(|family| (family.classifier_model_id, family.label_id, family.best_score)).collect();
    assert_eq!(families, vec![(3, 17, Some(0.7)), (5, DRONE_LABEL, Some(0.9)), (4, YAMNET_BIRD_LABEL, Some(0.95))]);
    let headline = call.headline_label().expect("labelled");
    assert_eq!((headline.label_id, headline.best_score), (17, Some(0.7)));
}

fn entity_update(bird_entity_id: u64, sources: &[(u64, u16)]) -> FieldMessage {
    entity_update_detaching(bird_entity_id, sources, &[])
}

fn entity_update_detaching(bird_entity_id: u64, sources: &[(u64, u16)], detached: &[(u64, u16)]) -> FieldMessage {
    let call_sources = |pairs: &[(u64, u16)]| pairs.iter().map(|&(call_id, cluster_index)| EntityCallSource { call_id, cluster_index }).collect();
    FieldMessage::BirdEntityUpdate(BirdEntityUpdate {
        bird_entity_id,
        event_log_sequence: 0,
        state: BirdEntityState::Pinpointed,
        island_id: ISLAND,
        position_east_north_up_m: Some([1.0, 2.0, 1.4]),
        bearing: None,
        likelihood_contour_east_north_m: Vec::new(),
        species_belief: Vec::new(),
        just_sang: true,
        last_heard_reference_sample_index: 0,
        relative_horizontal_sigma_m: Some(0.4),
        attributed_call_sources: call_sources(sources),
        detached_call_sources: call_sources(detached),
    })
}

/// An update of bird 100 at `east_m`, last heard at `last_heard_s`; no call means maintenance.
fn bird_moved_to(east_m: f32, last_heard_s: u64, call_id: Option<u64>) -> FieldMessage {
    let sources: Vec<(u64, u16)> = call_id.map(|call_id| (call_id, 0)).into_iter().collect();
    let FieldMessage::BirdEntityUpdate(update) = entity_update(100, &sources) else { unreachable!() };
    FieldMessage::BirdEntityUpdate(BirdEntityUpdate {
        position_east_north_up_m: Some([east_m, 2.0, 1.4]),
        just_sang: call_id.is_some(),
        last_heard_reference_sample_index: last_heard_s * 48_000,
        ..update
    })
}

/// (call the position belongs to, when that call was heard).
fn placement_after(records: &[FieldMessage]) -> Option<(u64, Option<u64>)> {
    let builder = builder_from(records);
    builder.entities[&100].placement.map(|placement| (placement.call_id, placement.heard_reference_sample_index.map(|index| index / 48_000)))
}

/// The host re-logs the old position with the new "last heard" when one phone re-hears a located bird.
#[test]
fn a_position_stays_with_the_call_it_was_determined_for() {
    let located = bird_moved_to(1.0, 40, Some(5));
    assert_eq!(placement_after(&[located.clone()]), Some((5, Some(40))));
    assert_eq!(placement_after(&[located.clone(), bird_moved_to(1.0, 98, Some(6))]), Some((5, Some(40))), "re-heard, not placed again");
    assert_eq!(placement_after(&[located, bird_moved_to(1.5, 98, Some(6))]), Some((6, Some(98))), "placed again");
}

#[test]
fn a_move_without_a_call_belongs_to_no_call() {
    let records = [bird_moved_to(1.0, 40, Some(5)), bird_moved_to(1.5, 40, None)];
    assert_eq!(placement_after(&records), None);
    let step_back = [bird_moved_to(1.0, 40, Some(5)), bird_moved_to(1.0, 40, None)];
    assert_eq!(placement_after(&step_back), Some((5, Some(40))), "maintenance that moved nothing");
}

/// A call that reached the host late moves the bird but not "last heard": its time is not in the update.
#[test]
fn a_late_call_places_the_bird_at_an_unknown_time() {
    let records = [bird_moved_to(1.0, 40, Some(5)), bird_moved_to(1.5, 40, Some(6))];
    assert_eq!(placement_after(&records), Some((6, None)));
    let second_source_of_one_call = [bird_moved_to(1.0, 40, Some(5)), bird_moved_to(1.5, 40, Some(5))];
    assert_eq!(placement_after(&second_source_of_one_call), Some((5, Some(40))));
}

/// Calls join entities by the host's attribution, never by label: two
/// calls with one label can be two birds, and one call can feed two.
#[test]
fn entity_updates_attribute_calls_by_source() {
    let records = [
        clock_model(ISLAND, 1),
        detection(REFERENCE, 1, 811, 0.8),
        membership(5, REFERENCE, 1, 20_000_000_000, 811, true),
        detection(REFERENCE, 2, 811, 0.8),
        membership(6, REFERENCE, 2, 22_000_000_000, 811, true),
        entity_update(100, &[(5, 0)]),
        entity_update(200, &[(6, 0)]),
        entity_update(100, &[(6, 1)]),
    ];
    let builder = builder_from(&records);
    let (first, second) = (&builder.calls[0], &builder.calls[1]);
    assert_eq!((first.sole_bird_entity_id(), first.bird_entity_ids()), (Some(100), vec![100]));
    assert_eq!(second.sole_bird_entity_id(), None, "two birds in one call: no single entity");
    assert_eq!(second.bird_entity_ids(), vec![200, 100]);
}

/// A perched-hop revert re-attributes a source: the latest update wins.
#[test]
fn a_later_update_naming_a_source_moves_it() {
    let records = [
        detection(REFERENCE, 1, 811, 0.8),
        membership(5, REFERENCE, 1, 20_000_000_000, 811, true),
        entity_update(100, &[(5, 0)]),
        entity_update(300, &[(5, 0)]),
    ];
    let builder = builder_from(&records);
    assert_eq!(builder.calls[0].sole_bird_entity_id(), Some(300));
}

#[test]
fn a_node_left_out_of_its_islands_latest_clock_model_has_lost_sync() {
    let synced = builder_from(&[clock_model(ISLAND, 1)]);
    let joiner = synced.node_clock_health(JOINER);
    assert!(joiner.clock_synced && !joiner.is_clock_reference);
    assert_eq!(joiner.clock_offset_sigma_s, Some(1.0 / 48_000.0));
    assert!(synced.node_clock_health(REFERENCE).is_clock_reference);
    let dropped = FieldMessage::ClockModel(ClockModel { island_id: ISLAND, clock_epoch: 2, reference_node_id: REFERENCE, node_clocks: Vec::new(), fitted_session_ms: 0 });
    let lost = builder_from(&[clock_model(ISLAND, 1), dropped]);
    let joiner = lost.node_clock_health(JOINER);
    assert!(!joiner.clock_synced);
    assert_eq!(joiner.clock_offset_sigma_s, None);
    assert!(!builder_from(&[]).node_clock_health(JOINER).clock_synced, "never synced");
}

#[test]
fn the_mirror_is_resolved_by_a_lock_or_a_confident_anchor() {
    use super::islands::mirror_resolved;
    assert!(mirror_resolved(true, None, 0.9));
    assert!(mirror_resolved(false, Some(0.95), 0.9));
    assert!(!mirror_resolved(false, Some(0.6), 0.9));
    assert!(!mirror_resolved(false, None, 0.9), "unanchored and unlocked: may be flipped");
}

/// A revert detaches a source without attributing it anywhere: the call
/// must stop naming the reverted bird even if no update re-attributes it.
#[test]
fn a_detached_source_leaves_its_entity() {
    let records = [
        detection(REFERENCE, 1, 811, 0.8),
        membership(5, REFERENCE, 1, 20_000_000_000, 811, true),
        entity_update(100, &[(5, 0)]),
        entity_update_detaching(100, &[], &[(5, 0)]),
    ];
    let builder = builder_from(&records);
    assert_eq!(builder.calls[0].sole_bird_entity_id(), None);
    assert!(builder.calls[0].bird_entity_ids().is_empty());
}
